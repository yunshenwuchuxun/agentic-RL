"""运行 Search-R1、ReTool 和 PyTrio-Jev 的 Modal 入口。"""

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import modal

import grpo
from math_data import load_math_data, read_rows
from modal_runtime import GPU_RESOURCES, IMAGE, MOUNT, VOLUME, load_policy


app = modal.App("agentic-rl-november")
image = IMAGE.add_local_python_source("agent_tasks", "jev")
HOTPOT = "hotpotqa/hotpot_qa"
HOTPOT_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"


def dataset_rows(task, train_size, eval_size, offset, eval_offset, math_dataset, jev_config="customer_service"):
    import jev

    if task == "search-r1":
        dataset, revision = HOTPOT, HOTPOT_REVISION
        files = ("distractor/train-00000-of-00002.parquet", "distractor/validation-00000-of-00001.parquet")
        columns = ["id", "question", "answer", "context"]
    elif task == "retool":
        return load_math_data(math_dataset, train_size, eval_size, offset, eval_offset)
    else:
        dataset, revision = jev.DATASET, jev.REVISION
        files = (f"{jev_config}/train-00000-of-00001.parquet", f"{jev_config}/test-00000-of-00001.parquet")
        columns = ["id", "state", "questions", "gold"]
    train = read_rows(dataset, revision, files[0], columns, train_size, offset)
    evaluation = read_rows(dataset, revision, files[1], columns, eval_size, eval_offset)
    return train, evaluation, {"dataset": dataset, "dataset_revision": revision,
                               "eval_dataset": dataset, "eval_dataset_revision": revision,
                               "dataset_config": jev_config if task == "pytrio-jev" else "distractor"}


@app.function(image=image, **GPU_RESOURCES)
def train(task: str, run_id: str, steps: int, batch_size: int, group_size: int,
          max_tokens: int, eval_size: int, max_calls: int, seed: int, offset: int,
          eval_offset: int, math_dataset: str, jev_config: str):
    import time

    import torch

    import agent_tasks
    import jev

    started = time.monotonic()
    train_rows, eval_rows, data = dataset_rows(
        task, steps * batch_size, eval_size, offset, eval_offset, math_dataset, jev_config,
    )
    VOLUME.commit()
    model, tokenizer, optimizer = load_policy(seed, learning_rate=1e-4 if task == "pytrio-jev" else 4e-5)
    checkpointing = task == "pytrio-jev" or max_tokens > 128
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    history = []
    if task == "pytrio-jev":
        train_examples = [jev.encode_record(tokenizer, row) for row in train_rows]
        eval_examples = [jev.encode_record(tokenizer, row) for row in eval_rows]
        before = jev.evaluate(model, eval_examples)
        model.train()
        for step in range(steps):
            start = step * batch_size
            metrics = jev.train_step(model, optimizer, train_examples[start : start + batch_size])
            metrics["step"] = step + 1
            history.append(metrics)
            print(json.dumps(metrics), flush=True)
        model.eval()
        after = jev.evaluate(model, eval_examples)
        control = None
    else:
        before = agent_tasks.evaluate(model, tokenizer, task, eval_rows, max_tokens, max_calls)
        print(f"Held-out before: {before['correct']}/{before['total']}, tools={before['tool_calls']}", flush=True)
        for step in range(steps):
            start = step * batch_size
            metrics = agent_tasks.train_step(
                model, tokenizer, optimizer, task, train_rows[start : start + batch_size],
                group_size, max_tokens, max_calls,
            )
            metrics["step"] = step + 1
            history.append(metrics)
            print(json.dumps({k: v for k, v in metrics.items() if k != "examples"}), flush=True)
        after = agent_tasks.evaluate(model, tokenizer, task, eval_rows, max_tokens, max_calls)
        control = agent_tasks.evaluate(model, tokenizer, task, eval_rows, max_tokens, 0)
    print(f"Held-out after: {after['correct']}/{after['total']}", flush=True)

    relative_path = Path("runs") / task / run_id
    remote = MOUNT / relative_path
    remote.mkdir(parents=True)
    updates = sum(step["optimizer_step"] for step in history)
    if updates:
        model.save_pretrained(remote / "adapter")
    result = {
        "algorithm": task, "run_id": run_id, "remote_path": str(relative_path),
        "model": grpo.MODEL, "model_revision": grpo.MODEL_REVISION,
        **data,
        "config": dict(steps=steps, batch_size=batch_size, group_size=group_size, max_tokens=max_tokens,
                       eval_size=eval_size, max_calls=max_calls, seed=seed, offset=offset,
                       eval_offset=eval_offset),
        "gpu": torch.cuda.get_device_name(), "seconds": round(time.monotonic() - started, 2),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "gradient_checkpointing": checkpointing,
        "optimizer_steps": updates, "history": history,
        "eval_before": before, "eval_after": after, "eval_without_tool": control,
    }
    if task in agent_tasks.TOOL_TAG:
        result["tool_instruction"] = agent_tasks.TOOL_INSTRUCTION[task]
        result["force_first_python_tag"] = task == "retool"
    (remote / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    VOLUME.commit()
    return result


@app.local_entrypoint()
def main(task: str, steps: int = 1, batch_size: int = 2, group_size: int = 3,
         max_tokens: int = 128, eval_size: int = 2, max_calls: int = 2, seed: int = 42,
         offset: int = 0, eval_offset: int = 0, math_dataset: str = "gsm8k",
         jev_config: str = "customer_service"):
    if task not in {"search-r1", "retool", "pytrio-jev"}:
        raise ValueError("Choose search-r1, retool, or pytrio-jev")
    if min(steps, batch_size, eval_size, max_calls, max_tokens) < 1 or group_size < 2 or min(offset, eval_offset) < 0:
        raise ValueError("Use positive sizes, at least two samples per group, and a nonnegative offset")
    if math_dataset not in {"gsm8k", "dapo-math"}:
        raise ValueError("Choose gsm8k or dapo-math")
    if jev_config not in {"customer_service", "all"}:
        raise ValueError("Choose customer_service or all for Jev")
    run_id = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    result = train.remote(task, run_id, steps, batch_size, group_size, max_tokens,
                          eval_size, max_calls, seed, offset, eval_offset, math_dataset, jev_config)
    path = Path(__file__).resolve().parent / result["remote_path"]
    path.mkdir(parents=True)
    (path / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    examples = [example for step in result["history"] for example in step.get("examples", [])]
    examples.extend(result["eval_after"]["examples"])
    (path / "examples.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in examples))
    print(f"Saved metrics and examples to {path}")
    print(f"Optimizer steps: {result['optimizer_steps']}/{steps}")
    if result["optimizer_steps"]:
        print(f"Modal Volume agentic-rl-grpo: {result['remote_path']}/adapter")
