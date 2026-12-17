"""对照已保存的 LoRA 与基座，在固定题段上评测。"""

import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import modal

from modal_runtime import GPU_RESOURCES, IMAGE, MOUNT, VOLUME, load_pretrained


app = modal.App("agentic-rl-heldout")
image = IMAGE.add_local_python_source("agent_tasks", "jev", "modal_tasks")


@app.function(image=image, **GPU_RESOURCES)
def evaluate(checkpoint: str, run_id: str, offset: int, size: int, max_tokens: int):
    import time

    import torch
    from peft import PeftModel

    import agent_tasks
    import grpo
    import jev
    from math_data import DAPO, load_math_data
    from modal_tasks import dataset_rows

    start = time.monotonic()
    checkpoint_dir = MOUNT / checkpoint
    source = json.loads((checkpoint_dir / "metrics.json").read_text())
    task = source.get("algorithm", "grpo")
    data_mode = "dapo-math" if source.get("dataset") == DAPO else "gsm8k"
    if task in {"grpo", "gspo", "dapo"}:
        _, rows, data = load_math_data(data_mode, 0, size, 0, offset)
    else:
        _, rows, data = dataset_rows(task, 0, size, 0, offset, data_mode,
                                     source.get("dataset_config", "customer_service"))
    base, tokenizer = load_pretrained(source["config"]["seed"])
    model = PeftModel.from_pretrained(base, checkpoint_dir / "adapter", is_trainable=False)
    model.eval()
    decisions = [jev.encode_record(tokenizer, row) for row in rows] if task == "pytrio-jev" else None
    max_calls = source["config"].get("max_calls", 2)

    def score():
        if decisions is not None:
            return jev.evaluate(model, decisions)
        if task in {"search-r1", "retool"}:
            return agent_tasks.evaluate(model, tokenizer, task, rows, max_tokens, max_calls)
        return grpo.evaluate(model, tokenizer, rows, max_tokens, capture_examples=True)

    with model.disable_adapter():
        before = score()
    after = score()
    no_tool = agent_tasks.evaluate(model, tokenizer, task, rows, max_tokens, 0) if task in {"search-r1", "retool"} else None
    path = Path("runs") / "heldout" / task / run_id
    result = {
        "algorithm": task, "run_id": run_id, "checkpoint": checkpoint, "remote_path": str(path),
        **data, "offset": offset, "size": size, "max_tokens": max_tokens,
        "eval_question_ids": [row.get("id") or sha256(row["question"].encode()).hexdigest() for row in rows],
        "eval_before": before, "eval_after": after, "eval_without_tool": no_tool,
        "gpu": torch.cuda.get_device_name(),
        "seconds": round(time.monotonic() - start, 2),
    }
    (MOUNT / path).mkdir(parents=True)
    (MOUNT / path / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    VOLUME.commit()
    return result


@app.local_entrypoint()
def main(checkpoint: str, offset: int = 0, size: int = 8, max_tokens: int = 256):
    parts = Path(checkpoint).parts
    if not parts or parts[0] != "runs" or ".." in parts or offset < 0 or min(size, max_tokens) < 1:
        raise ValueError("Use a run folder under runs/ and valid evaluation sizes")
    run_id = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    result = evaluate.remote(checkpoint, run_id, offset, size, max_tokens)
    folder = Path(__file__).resolve().parent / result["remote_path"]
    folder.mkdir(parents=True)
    examples = result["eval_after"].get("examples", [])
    if examples:
        (folder / "examples.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in examples))
    temporary = folder / "metrics.tmp"
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(folder / "metrics.json")
    print(f"Saved held-out results to {folder}")
    before, after = result["eval_before"], result["eval_after"]
    print(f"Held-out change: {before['correct']}/{before['total']} → {after['correct']}/{after['total']}")
