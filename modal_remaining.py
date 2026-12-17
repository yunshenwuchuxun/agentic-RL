"""其余九章的 Modal 入口。"""

from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import modal

from modal_runtime import GPU_RESOURCES, IMAGE, MOUNT, VOLUME, load_policy


app = modal.App("agentic-rl-remaining")
distill_image = IMAGE.add_local_python_source("distillation")


@app.function(image=distill_image, **GPU_RESOURCES)
def run_distillation(task: str, run_id: str, steps: int, offset: int, max_tokens: int, seed: int):
    import time

    import torch

    import distillation
    import grpo

    start = time.monotonic()
    path = Path("runs") / task / run_id
    output = MOUNT / path
    output.mkdir(parents=True, exist_ok=True)
    model, tokenizer, optimizer = load_policy(seed)
    result = distillation.train(task, model, tokenizer, optimizer, output, steps, offset, max_tokens)
    result = dict(result, task=task, run_id=run_id, remote_path=str(path), model=grpo.MODEL,
                  model_revision=grpo.MODEL_REVISION, gpu=torch.cuda.get_device_name(),
                  peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                  config=dict(steps=steps, offset=offset, max_tokens=max_tokens, seed=seed),
                  seconds=round(time.monotonic() - start, 2))
    (output / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    VOLUME.commit()
    return result


def save_local(result):
    output = Path(__file__).resolve().parent / result["remote_path"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "examples.jsonl").open("w", encoding="utf-8") as stream:
        for sample in result["examples"]:
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
    temporary = output / "metrics.tmp"
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(output / "metrics.json")
    print(f"Saved {result['task']} results to {output}", flush=True)
    print(f"Optimizer steps: {result['optimizer_steps']}", flush=True)


@app.local_entrypoint()
def distill(task: str, steps: int = 2, offset: int = 0, max_tokens: int = 128, seed: int = 23):
    if task not in {"opsd", "general-opd", "medical-opd"}:
        raise ValueError("Choose opsd, general-opd, or medical-opd")
    if not (1 <= steps <= 8 and 32 <= max_tokens <= 384 and offset >= 0):
        raise ValueError("Use up to 8 steps and 32–384 new tokens")
    run_id = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    save_local(run_distillation.remote(task, run_id, steps, offset, max_tokens, seed))
