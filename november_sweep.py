"""在 11 月账期内分批扩大六项实验的评测。"""

import argparse
from collections import Counter, defaultdict
import json
import subprocess
import sys
import time
from datetime import datetime
from decimal import Decimal
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parent
JOURNAL = ROOT / "runs" / "november_sweep.jsonl"
OUTPUT = ROOT / "runs" / "november_sweep.log"
HELDOUT = ROOT / "runs" / "heldout"
TZ = ZoneInfo("Asia/Shanghai")
DEADLINE = datetime(2026, 12, 1, tzinfo=TZ)
BUDGET = Decimal("30")
TARGETS = {"grpo": 3, "gspo": 4, "dapo": 5, "search-r1": 6, "retool": 6, "pytrio-jev": 3}
MAX_DOLLARS_PER_SECOND = Decimal("0.00075")
MIN_JOB_CREDIT = Decimal("0.025")


def credits_used():
    command = ["modal", "billing", "summary", "--for", "2026-11", "--json"]
    for attempt in range(4):
        try:
            billing = subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
            usage = json.loads(billing.stdout)
            break
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError):
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    if Decimal(usage["billed_cost"]) > 0:
        raise RuntimeError("The workspace reports out-of-pocket charges")
    return -Decimal(usage["adjustments"].get("credits", "0"))


def verified_runs():
    checkpoints = {}
    for task in TARGETS:
        for path in sorted((ROOT / "runs" / task).glob("*/metrics.json")):
            result = json.loads(path.read_text())
            if not result.get("optimizer_steps"):
                continue
            if task in {"search-r1", "retool"} and not any(
                step.get("effective_tool_episodes") for step in result["history"]
            ):
                continue
            if task in {"grpo", "gspo", "dapo"} and result.get("dataset") != "openai/gsm8k":
                continue
            checkpoints[task] = result
    missing = TARGETS.keys() - checkpoints.keys()
    if missing:
        raise RuntimeError(f"Verify a training run first for {', '.join(sorted(missing))}")
    return checkpoints


def load_journal():
    if not JOURNAL.exists():
        return []
    return [json.loads(line) for line in JOURNAL.read_text().splitlines()]


def heldout_results():
    return [json.loads(path.read_text()) for path in sorted(HELDOUT.glob("*/*/metrics.json"))]


def choose_batch(checkpoints, history, remaining):
    estimated = dict.fromkeys(TARGETS, Decimal("0"))
    offsets = {task: row["config"].get("eval_offset", 0) + row["config"]["eval_size"]
               for task, row in checkpoints.items()}
    failures = Counter()
    for entry in history:
        task = entry["task"]
        estimated[task] += Decimal(entry["used_for_batch"])
        if entry["checkpoint"] != checkpoints[task]["remote_path"]:
            continue
        if entry["status"] != "saved":
            failures[task, entry["offset"]] += 1
    for row in sorted(heldout_results(), key=lambda entry: entry["offset"]):
        task = row["algorithm"]
        if row["checkpoint"] == checkpoints[task]["remote_path"] and row["offset"] <= offsets[task]:
            offsets[task] = max(offsets[task], row["offset"] + row["size"])

    limits = {task: 1319 for task in TARGETS}
    limits["search-r1"] = 7405
    limits["pytrio-jev"] = (
        100 if checkpoints["pytrio-jev"].get("dataset_config", "customer_service") == "customer_service" else 400
    )
    if checkpoints["retool"].get("eval_dataset") == "yentinglin/aime_2025":
        limits["retool"] = 30
    available = [task for task in TARGETS if offsets[task] < limits[task] and failures[task, offsets[task]] < 2]
    if not available:
        raise RuntimeError("All remaining evaluation ranges are exhausted or have failed twice")

    # 尾批优先用字段分类评测。其他批次按各实验预算的使用比例排序。
    tail = remaining < Decimal("0.35")
    task = "pytrio-jev" if tail and "pytrio-jev" in available else min(
        available, key=lambda name: estimated[name] / TARGETS[name]
    )
    row = checkpoints[task]
    offset = offsets[task]
    if task == "pytrio-jev":
        size = 8 if tail else 40
    else:
        size = 6 if task in {"search-r1", "retool"} else 8
    max_tokens = 192 if task in {"search-r1", "retool"} else 384
    if remaining < Decimal("0.10"):
        size = 1
        max_tokens = min(max_tokens, 96)
    if failures[task, offset]:
        size = max(1, size // 2)
    size = min(size, limits[task] - offset)
    return task, row["remote_path"], offset, size, max_tokens


def write_progress(credits):
    cohorts = defaultdict(Counter)
    seen = set()
    for row in heldout_results():
        key = row["algorithm"], row["checkpoint"], row["max_tokens"]
        test_range = key, row["offset"], row["size"]
        if test_range in seen:
            continue
        seen.add(test_range)
        totals = cohorts[key]
        totals["rows"] += row["size"]
        for label in ("before", "after", "without_tool"):
            score = row.get(f"eval_{label}")
            if score is not None:
                totals[f"{label}_correct"] += score["correct"]
                totals[f"{label}_total"] += score["total"]
    remaining = max(BUDGET - credits, Decimal("0"))
    lines = [
        "# 11 月独立评测", "",
        f"截至 {datetime.now(TZ):%Y-%m-%d %H:%M CST}，工作区 11 月抵扣 ${credits:.2f}，实付 $0，剩余 ${remaining:.2f}。", "",
        "每行合并同一适配器、同一生成上限已经完成的题段。PyTrio-Jev 的分数按决策字段计数。", "",
        "| 实验 | 训练记录 | 生成上限 | 题数 | 基座 | LoRA | LoRA 关工具 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (task, checkpoint, max_tokens), totals in sorted(cohorts.items()):
        before = f"{totals['before_correct']}/{totals['before_total']}"
        after = f"{totals['after_correct']}/{totals['after_total']}"
        control = f"{totals['without_tool_correct']}/{totals['without_tool_total']}" if totals["without_tool_total"] else "—"
        run_id = Path(checkpoint).name
        lines.append(f"| {task} | [{run_id}](../{task}/{run_id}/metrics.json) | {max_tokens} | {totals['rows']} | {before} | {after} | {control} |")
    HELDOUT.mkdir(parents=True, exist_ok=True)
    path = HELDOUT / "summary.md"
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(path)


def run_batches(dry_run):
    while datetime.now(TZ) < DEADLINE:
        before = credits_used()
        remaining = BUDGET - before
        if remaining < MIN_JOB_CREDIT:
            if not dry_run:
                write_progress(before)
            print(f"Month-end ledger: ${before} used; ${max(remaining, 0)} remaining", flush=True)
            return
        task, checkpoint, offset, size, max_tokens = choose_batch(verified_runs(), load_journal(), remaining)
        command = ["modal", "run", "modal_eval.py", "--checkpoint", checkpoint,
                   "--offset", str(offset), "--size", str(size), "--max-tokens", str(max_tokens)]
        cutoff = (DEADLINE - datetime.now(TZ)).total_seconds()
        max_seconds = min(1250, int(remaining / MAX_DOLLARS_PER_SECOND), int(cutoff))
        print(f"${remaining} available. Testing {task}, rows {offset}–{offset + size - 1} (limit {max_seconds}s).", flush=True)
        if dry_run or max_seconds < 30:
            return

        began = time.monotonic()
        status = "failed"
        try:
            subprocess.run(command, cwd=ROOT, timeout=max_seconds, check=True)
            status = "saved"
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            print(f"{task} did not save results at rows {offset}–{offset + size - 1}: {error}", flush=True)
        finally:
            after = credits_used()
            predicted = Decimal(str(time.monotonic() - began)) * Decimal("0.00039")
            change = max(after - before, predicted if status == "saved" else Decimal("0"))
            with JOURNAL.open("a") as stream:
                stream.write(json.dumps({
                    "task": task, "checkpoint": checkpoint, "offset": offset, "size": size,
                    "status": status, "recorded_credit_before": str(before),
                    "recorded_credit_after": str(after), "used_for_batch": str(change.quantize(Decimal("0.001"))),
                    "finished_at": datetime.now(TZ).isoformat(),
                }) + "\n")
            write_progress(after)
    print("November evaluation window has ended.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--foreground", action="store_true", help="在当前终端执行队列")
    args = parser.parse_args()
    if args.dry_run:
        run_batches(True)
        return
    JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    if not args.foreground:
        with OUTPUT.open("a") as output:
            process = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()), "--foreground"],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print(f"Started November evaluation queue at PID {process.pid}; output: {OUTPUT}", flush=True)
        return
    with (JOURNAL.parent / ".november_sweep.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        run_batches(False)


if __name__ == "__main__":
    main()
