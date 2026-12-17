"""Modal 运行入口。训练算法在 grpo.py。"""

import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import modal

from modal_runtime import GPU_RESOURCES, IMAGE, MOUNT, VOLUME, load_policy


app = modal.App("agentic-rl-grpo")


@app.function(image=IMAGE, **GPU_RESOURCES)
def run(run_id: str, steps: int, batch_size: int, group_size: int, max_tokens: int,
        eval_size: int, seed: int, algorithm: str, candidate_multiplier: int,
        train_offset: int, eval_offset: int, math_dataset: str):
    import time

    import torch

    import grpo
    from math_data import load_math_data

    started = time.monotonic()
    candidates_per_step = batch_size * candidate_multiplier if algorithm == "dapo" else batch_size
    train_rows, eval_rows, data = load_math_data(
        math_dataset, steps * candidates_per_step, eval_size, train_offset, eval_offset
    )
    VOLUME.commit()
    model, tokenizer, optimizer = load_policy(seed)
    checkpointing = max_tokens > 256
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    eval_before = grpo.evaluate(model, tokenizer, eval_rows, max_tokens) if eval_rows else None
    if eval_before:
        print(f"Held-out before: {eval_before}", flush=True)

    history = []
    start = 0
    for step in range(steps):
        metrics = grpo.train_step(
            model, tokenizer, optimizer, train_rows[start : start + candidates_per_step],
            group_size, max_tokens, algorithm=algorithm,
            target_groups=batch_size if algorithm == "dapo" else None,
        )
        start += metrics["candidate_groups"]
        metrics["step"] = step + 1
        history.append(metrics)
        print(json.dumps({k: v for k, v in metrics.items() if k != "examples"}), flush=True)

    eval_after = grpo.evaluate(model, tokenizer, eval_rows, max_tokens) if eval_rows else None
    if eval_after:
        print(f"Held-out after: {eval_after}", flush=True)
    updates = sum(step["optimizer_step"] for step in history)
    relative_path = Path("runs") / algorithm / run_id
    run_path = MOUNT / relative_path
    run_path.mkdir(parents=True)
    if updates:
        model.save_pretrained(run_path / "adapter")
    result = {
        "run_id": run_id,
        "algorithm": algorithm,
        "remote_path": str(relative_path),
        "model": grpo.MODEL,
        "model_revision": grpo.MODEL_REVISION,
        **data,
        "train_question_ids": [sha256(row["question"].encode()).hexdigest() for row in train_rows[:start]],
        "eval_question_ids": [sha256(row["question"].encode()).hexdigest() for row in eval_rows],
        "config": dict(steps=steps, batch_size=batch_size, group_size=group_size,
                       max_tokens=max_tokens, eval_size=eval_size, seed=seed,
                       candidate_groups_per_step=candidates_per_step,
                       train_offset=train_offset, eval_offset=eval_offset),
        "gpu": torch.cuda.get_device_name(),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "gradient_checkpointing": checkpointing,
        "seconds": round(time.monotonic() - started, 2),
        "optimizer_steps": updates,
        "eval_before": eval_before,
        "eval_after": eval_after,
        "history": history,
    }
    (run_path / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    VOLUME.commit()
    return result


def save_local(result):
    local_path = Path(__file__).resolve().parent / result["remote_path"] / "metrics.json"
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    paired_examples = []
    for step in result["history"]:
        if step["examples"]:
            for reward in (1.0, 0.0):
                sample = next(example for example in step["examples"] if example["reward"] == reward)
                paired_examples.append({"step": step["step"], **sample})
    if paired_examples:
        (local_path.parent / "examples.jsonl").write_text(
            "".join(json.dumps(example, ensure_ascii=False) + "\n" for example in paired_examples)
        )
    print(f"Saved metrics to {local_path}")
    print(f"Optimizer steps: {result['optimizer_steps']}/{result['config']['steps']}")
    if result["optimizer_steps"]:
        print(f"Modal Volume agentic-rl-grpo: {result['remote_path']}/adapter")


@app.local_entrypoint()
def main(steps: int = 3, batch_size: int = 4, group_size: int = 4, max_tokens: int = 256,
         eval_size: int = 8, seed: int = 42, algorithm: str = "grpo", candidate_multiplier: int = 2,
         train_offset: int = 0, eval_offset: int = 0, math_dataset: str = "gsm8k"):
    algorithms = ("grpo", "gspo", "dapo") if algorithm == "compare" else (algorithm,)
    if any(name not in {"grpo", "gspo", "dapo"} for name in algorithms):
        raise ValueError("Choose grpo, gspo, dapo, or compare")
    if not 1 <= candidate_multiplier <= 3:
        raise ValueError("Use a DAPO candidate multiplier between 1 and 3")
    if not (1 <= steps <= 10 and 1 <= batch_size <= 4 and 2 <= group_size <= 8):
        raise ValueError("Use 1–10 steps, 1–4 questions per step, and 2–8 samples per question")
    if not (1 <= max_tokens <= 512 and 0 <= eval_size <= 32):
        raise ValueError("Use 1–512 new tokens and 0–32 evaluation questions")
    if train_offset < 0 or eval_offset < 0:
        raise ValueError("Dataset offsets must be nonnegative")
    if math_dataset not in {"gsm8k", "dapo-math"} or math_dataset == "dapo-math" and eval_offset + eval_size > 30:
        raise ValueError("Choose gsm8k or dapo-math with an AIME25 range ending at 30")

    run_id = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    reference_ids = None
    for name in algorithms:
        print(f"Starting {name} ({run_id})", flush=True)
        result = run.remote(
            run_id, steps, batch_size, group_size, max_tokens, eval_size, seed, name,
            1 if algorithm == "compare" else candidate_multiplier, train_offset, eval_offset, math_dataset,
        )
        save_local(result)
        ids = result["train_question_ids"], result["eval_question_ids"]
        if reference_ids is not None and ids != reference_ids:
            raise RuntimeError("Comparison jobs used different questions")
        reference_ids = ids
