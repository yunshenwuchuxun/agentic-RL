"""用固定检索语料和本地模型裁判复现 Tournament-GRPO。"""

import random
from statistics import mean

import agent_tasks
import alf_labs
import distillation
import grpo
from math_data import read_rows


HOTPOT = ("hotpotqa/hotpot_qa", "1908d6afbbead072334abe2965f91bd2709910ab")


def report(model, tokenizer, row, max_tokens, training):
    import torch

    turns, scout = agent_tasks.rollout(model, tokenizer, "search-r1", row, 80, 1, training=training)
    evidence = "\n".join(t["content"] for t in scout["trace"] if t["role"] == "tool")
    request = f"Write a short research report for the question. Give the direct answer in <answer>...</answer> " \
              f"and cite evidence with the source titles.\nQuestion: {row['question']}\nSources:\n{evidence or '(none returned)'}"
    prompt = alf_labs.encode(tokenizer, [{"role": "user", "content": request}])
    tokens = distillation.generate(model, tokenizer, prompt, max_tokens, sampling=training)
    if training:
        with torch.no_grad():
            old = grpo.completion_logprobs(model, prompt, tokens)
        turns.append(agent_tasks.Turn(prompt, tokens, old))
    answer = tokenizer.decode(tokens.tolist(), skip_special_tokens=True)
    _, correct = agent_tasks.grade("search-r1", answer, row["answer"])
    return turns, {"report": answer, "correct": correct, "search_trajectory": scout["trace"],
                   "tool_calls": scout["tool_calls"], "sources": evidence}


def match(model, tokenizer, row, first, second, choices):
    import torch

    template = "Choose the more accurate, evidence-grounded research report. Use reference answer and sources. " \
               "Prefer precise answers and supported claims. Reply with A or B only.\n" \
               "Question: {question}\nReference answer: {answer}\nReport A: {first}\nReport B: {second}"

    def score(a, b):
        def format_report(candidate):
            return candidate["report"] + "\nRetrieved sources: " + candidate["sources"][:1100]
        prompt = template.format(question=row["question"], answer=row["answer"],
                                 first=format_report(a), second=format_report(b))
        tokens = alf_labs.encode(tokenizer, [{"role": "user", "content": prompt}])
        result = alf_labs.logits(model, tokens, choices)
        return (result[0] - result[1]).item()

    with model.disable_adapter(), torch.no_grad():
        margin = (score(first, second) - score(second, first)) / 2
    return margin


def bracket(model, tokenizer, row, scores, seed):
    rng = random.Random(seed)
    choices = alf_labs.options(tokenizer, 2)
    wins = [0] * len(scores)
    judges = []
    for repeat in range(2):
        active = list(range(len(scores)))
        rng.shuffle(active)
        round_index = 0
        while len(active) > 1:
            winners = []
            for left, right in zip(active[::2], active[1::2], strict=True):
                margin = match(model, tokenizer, row, scores[left], scores[right], choices)
                winner = left if margin > 0 else right
                winners.append(winner)
                wins[winner] += 1
                judges.append(dict(repeat=repeat, round=round_index, candidates=[left, right], winner=winner, margin=margin))
            round_index += 1
            active = winners
    return wins, judges


def run(model, tokenizer, optimizer, output, steps, offset, max_tokens, seed):
    import torch

    columns = ["id", "question", "answer", "context"]
    train = read_rows(*HOTPOT, "distractor/train-00000-of-00002.parquet", columns, steps, 32 + offset)
    test = read_rows(*HOTPOT, "distractor/validation-00000-of-00001.parquet", columns, 2, 20)

    def evaluate():
        cases = [report(model, tokenizer, row, max_tokens, False)[1] for row in test]
        return {"correct": sum(r["correct"] for r in cases), "total": len(cases), "examples": cases}

    before = evaluate()
    history, samples = [], []
    for n, row in enumerate(train):
        group = [report(model, tokenizer, row, max_tokens, True) for _ in range(4)]
        reports = [record for _, record in group]
        wins, matches = bracket(model, tokenizer, row, reports, seed + n)
        span = max(wins) - min(wins) or 1
        advantages = [(value - mean(wins)) / span for value in wins]
        tasks = [(turn, weight) for (turns, _), weight in zip(group, advantages, strict=True) if weight for turn in turns]
        tokens = sum(len(turn.tokens) for turn, _ in tasks)
        optimizer.zero_grad(set_to_none=True)
        for turn, advantage in tasks:
            ratio = grpo.completion_logprobs(model, turn.prompt, turn.tokens) - turn.old_logprobs
            grpo.policy_loss(ratio, advantage, "grpo", tokens)[0].backward()
        parameters = [p.grad for p in model.parameters() if p.grad is not None]
        grad = torch.nn.utils.get_total_norm(parameters, error_if_nonfinite=True).item() if parameters else 0.0
        if grad:
            optimizer.step()
        metrics = {"optimizer_step": bool(grad), "grad_norm": grad, "train_tokens": tokens, "wins": wins,
                   "matches": matches, "research_question": row["question"], "reference": row["answer"]}
        history.append(metrics)
        if n == 0:
            samples.append(dict(metrics, candidates=reports, advantages=advantages))
        print(f"tournament group {n + 1}: {len(matches)} comparisons, rewards={wins}, gradient={grad:.5f}", flush=True)

    after = evaluate()
    updates = sum(step["optimizer_step"] for step in history)
    if updates:
        model.save_pretrained(output / "adapter")
    return {"optimizer_steps": updates, "history": history, "adapter": "adapter" if updates else None,
            "data_sources": [HOTPOT], "eval_before": before, "eval_after": after, "examples": samples + after["examples"]}
