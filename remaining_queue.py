"""在 11 月的实际额度中串行启动其余实验。"""

import argparse
from datetime import datetime
from fcntl import LOCK_EX, flock
import json
import subprocess
import time

from november_sweep import BUDGET, DEADLINE, MAX_DOLLARS_PER_SECOND, ROOT, TZ, credits_used


RUNS = ROOT / "runs"
JOURNAL = RUNS / "remaining_queue.jsonl"
DISTILL = ("opsd", "general-opd", "medical-opd")
VISUAL = ("vision-grpo", "spec-o3")
ENVIRONMENT = ("alfworld", "tempo", "agentopsd")
TOURNAMENT = "tournament-grpo"
TASKS = (*DISTILL, VISUAL[0], *ENVIRONMENT, VISUAL[1], TOURNAMENT)
OURS = {"agentic-rl-heldout", "agentic-rl-remaining", "agentic-rl-visual", "agentic-rl-environment", "agentic-rl-tournament"}


def wait_for_evaluation():
    until = time.monotonic() + 1250
    while time.monotonic() < until:
        response = subprocess.run(["modal", "app", "list", "--json"], check=True, capture_output=True, timeout=30)
        ours = [app for app in json.loads(response.stdout) if app["description"] in OURS]
        if all(app["state"] == "stopped" for app in ours):
            return
        time.sleep(5)
    raise RuntimeError("A previous experiment is still active")


def verified(task):
    for path in sorted((RUNS / task).glob("*/metrics.json"), reverse=True):
        row = json.loads(path.read_text())
        if row.get("optimizer_steps") and row.get("adapter") and (path.parent / "examples.jsonl").stat().st_size:
            return row["remote_path"]
    return None


def launch(task, offset, answer_prefix=False):
    before = credits_used()
    remaining = BUDGET - before
    deadline = (DEADLINE - datetime.now(TZ)).total_seconds()
    max_seconds = min(1250, int(remaining / MAX_DOLLARS_PER_SECOND), int(deadline))
    if max_seconds < 150:
        raise RuntimeError(f"Not enough November credit or time to start {task}: ${remaining:.2f}")
    if task in DISTILL:
        entrypoint = "modal_remaining.py::distill"
    elif task in VISUAL:
        entrypoint = "modal_labs.py::visual"
    elif task in ENVIRONMENT:
        entrypoint = "modal_labs.py::environment"
    else:
        entrypoint = "modal_labs.py::tournament"
    command = ["modal", "run", entrypoint, "--offset", str(offset)]
    if task != TOURNAMENT:
        command.extend(["--task", task])
    if task in VISUAL and answer_prefix:
        command.append("--answer-prefix")
        if task == "vision-grpo":
            command.extend(["--steps", "6", "--group-size", "6"])
    print(f"{task}: ${remaining:.2f} available; wall-time limit {max_seconds}s", flush=True)
    returncode = 1
    try:
        returncode = subprocess.run(command, cwd=ROOT, timeout=max_seconds).returncode
    except subprocess.TimeoutExpired:
        print(f"{task} reached its time limit", flush=True)
    after = credits_used()
    saved = verified(task) if returncode == 0 else None
    with JOURNAL.open("a") as stream:
        stream.write(json.dumps({"task": task, "status": "saved" if saved else "failed", "remote_path": saved,
                                 "credits_before": str(before), "credits_after": str(after),
                                 "finished_at": datetime.now(TZ).isoformat()}) + "\n")
    return bool(saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", choices=TASKS)
    parser.add_argument("--offset", default=0, type=int)
    parser.add_argument("--answer-prefix", action="store_true")
    args = parser.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    failures = []
    with (RUNS / ".november_sweep.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        for task in args.tasks:
            if verified(task):
                print(f"{task} already has verified local results", flush=True)
                continue
            wait_for_evaluation()
            if not launch(task, args.offset, args.answer_prefix):
                failures.append(task)
    if failures:
        raise SystemExit("Pending verification: " + ", ".join(failures))


if __name__ == "__main__":
    main()
