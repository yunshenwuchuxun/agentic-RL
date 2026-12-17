"""Modal 视觉、TextWorld 与研究报告实验。"""

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from uuid import uuid4

import modal

from modal_runtime import CORE_IMAGE, GPU_RESOURCES, IMAGE, MOUNT, VOLUME, load_policy


visual_app = modal.App("agentic-rl-visual")
environment_app = modal.App("agentic-rl-environment")
tournament_app = modal.App("agentic-rl-tournament")
visual_image = CORE_IMAGE.uv_pip_install("torchvision==0.24.1", "matplotlib==3.10.8").add_local_python_source(
    "grpo", "math_data", "modal_runtime", "visual_policy", "distillation",
)
environment_image = CORE_IMAGE.apt_install("build-essential", "cmake", "git").uv_pip_install(
    "alfworld==0.4.2", "textworld[pddl]==1.7.0", "numpy<2",
).add_local_python_source("grpo", "math_data", "modal_runtime", "alf_labs")
tournament_image = IMAGE.add_local_python_source("tournament_lab", "agent_tasks", "alf_labs", "distillation")
GAMES = MOUNT / "datasets" / "alfworld" / "0.4.2"


def prepare(task, run_id, seed):
    path = Path("runs") / task / run_id
    (MOUNT / path).mkdir(parents=True, exist_ok=True)
    return path, load_policy(seed)


def finish(result, path, model_time, config):
    import torch
    import grpo

    task, run_id = path.parts[-2:]
    result = dict(result, task=task, run_id=run_id, remote_path=str(path), model=grpo.MODEL,
                  model_revision=grpo.MODEL_REVISION, gpu=torch.cuda.get_device_name(),
                  peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                  config=config, seconds=round(time.monotonic() - model_time, 2))
    (MOUNT / path / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    VOLUME.commit()
    return result


@visual_app.function(image=visual_image, **dict(GPU_RESOURCES, gpu=["L40S", "A100-40GB", "A10"]))
def run_visual(task: str, run_id: str, steps: int, offset: int, max_tokens: int, group_size: int, seed: int, answer_prefix: bool):
    from transformers import AutoProcessor
    import grpo
    import visual_policy

    model_time = time.monotonic()
    path, (model, _, optimizer) = prepare(task, run_id, seed)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    processor = AutoProcessor.from_pretrained(grpo.MODEL, revision=grpo.MODEL_REVISION)
    result = visual_policy.run(task, model, processor, optimizer, MOUNT / path, steps, offset, max_tokens, group_size, answer_prefix)
    config = dict(steps=steps, offset=offset, max_tokens=max_tokens, group_size=group_size, seed=seed,
                  answer_prefix=answer_prefix, gradient_checkpointing=True)
    return finish(result, path, model_time, config)


@environment_app.function(image=environment_image, **GPU_RESOURCES)
def run_environment(task: str, run_id: str, steps: int, offset: int, max_turns: int, group_size: int, seed: int):
    import alf_labs

    model_time = time.monotonic()
    alf_labs.prepare_games(GAMES)
    VOLUME.commit()
    path, (model, tokenizer, optimizer) = prepare(task, run_id, seed)
    result = alf_labs.run(task, model, tokenizer, optimizer, MOUNT / path, GAMES, steps, offset, max_turns, group_size)
    return finish(result, path, model_time, dict(steps=steps, offset=offset, max_turns=max_turns, group_size=group_size, seed=seed))


@tournament_app.function(image=tournament_image, **GPU_RESOURCES)
def run_tournament(run_id: str, steps: int, offset: int, max_tokens: int, seed: int):
    import tournament_lab

    model_time = time.monotonic()
    path, (model, tokenizer, optimizer) = prepare("tournament-grpo", run_id, seed)
    result = tournament_lab.run(model, tokenizer, optimizer, MOUNT / path, steps, offset, max_tokens, seed)
    return finish(result, path, model_time, dict(steps=steps, offset=offset, max_tokens=max_tokens, group_size=4, seed=seed))


def new_id():
    return f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"


def save_local(result):
    from modal_remaining import save_local as save

    save(result)


@visual_app.local_entrypoint()
def visual(task: str, steps: int = 4, offset: int = 0, max_tokens: int = 96, group_size: int = 4, seed: int = 23,
           answer_prefix: bool = False):
    if task not in {"vision-grpo", "spec-o3"} or not (1 <= steps <= 8 and offset >= 0 and 2 <= group_size <= 6 and 24 <= max_tokens <= 256):
        raise ValueError("Choose vision-grpo or spec-o3 with up to 8 groups and 256 tokens")
    save_local(run_visual.remote(task, new_id(), steps, offset, max_tokens, group_size, seed, answer_prefix))


@environment_app.local_entrypoint()
def environment(task: str, steps: int = 4, offset: int = 0, max_turns: int = 8, group_size: int = 4, seed: int = 23):
    if task not in {"alfworld", "tempo", "agentopsd"} or not (1 <= steps <= 12 and offset >= 0 and 2 <= max_turns <= 12 and 2 <= group_size <= 6):
        raise ValueError("Choose alfworld, tempo, or agentopsd")
    save_local(run_environment.remote(task, new_id(), steps, offset, max_turns, group_size, seed))


@tournament_app.local_entrypoint()
def tournament(steps: int = 2, offset: int = 0, max_tokens: int = 112, seed: int = 23):
    if not (1 <= steps <= 8 and offset >= 0 and 32 <= max_tokens <= 256):
        raise ValueError("Use up to 8 groups and 256 tokens")
    save_local(run_tournament.remote(new_id(), steps, offset, max_tokens, seed))
