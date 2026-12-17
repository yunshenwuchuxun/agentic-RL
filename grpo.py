"""在同一数学任务上比较 GRPO、GSPO 和 DAPO 的同步训练逻辑。"""

import re
import time
from dataclasses import dataclass
from decimal import Decimal
from statistics import mean, stdev
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


MODEL = "Qwen/Qwen3.5-4B"
MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
DATASET = "openai/gsm8k"
DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866"
QUESTION_SUFFIX = r" Provide a numerical answer without units, written inside \boxed{}."
# 沿用上游的 few-shot 提示，减少提示词差异对奖励的影响。
EXAMPLE = [
    {"role": "user", "content": "How many r's are in strawberry?" + QUESTION_SUFFIX},
    {
        "role": "assistant",
        "content": (
            "<think>\n\n</think>\n\n"
            "Let's spell the word out and number all the letters: "
            "1) s 2) t 3) r 4) a 5) w 6) b 7) e 8) r 9) r 10) y. "
            "We have r's at positions 3, 8, and 9. "
            r"There are three r's. \boxed{3}"
        ),
    },
]


@dataclass
class Rollout:
    tokens: "Tensor"
    old_logprobs: "Tensor"
    text: str
    reward: float


def normalize_answer(answer: str) -> str:
    return answer.replace(",", "").strip().rstrip(".")


def grade_answer(text: str, reference: str) -> float:
    """提取最后一个 boxed 答案，与 GSM8K 的 #### 最终答案比较。"""
    expected = normalize_answer(reference.rsplit("####", 1)[1])
    matches = re.findall(r"\\boxed\{([^}]+)\}", text)
    if not matches:
        return 0.0
    actual = normalize_answer(matches[-1])
    if actual == expected:
        return 1.0
    if all(re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value) for value in (actual, expected)):
        return float(Decimal(actual) == Decimal(expected))
    return 0.0


def build_prompt(tokenizer, question: str) -> "Tensor":
    import torch

    messages = [*EXAMPLE, {"role": "user", "content": question + QUESTION_SUFFIX}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    tokens = tokenizer.encode(text, add_special_tokens=False)
    return torch.tensor([tokens], device="cuda")


def sample_group(model, tokenizer, prompt, reference, group_size, max_tokens):
    import torch
    from transformers import GenerationConfig

    eos = tokenizer.eos_token_id
    generation = GenerationConfig(
        do_sample=True,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        eos_token_id=eos,
        pad_token_id=tokenizer.pad_token_id,
        max_new_tokens=max_tokens,
        num_return_sequences=group_size,
        use_cache=True,
        return_dict_in_generate=True,
        output_scores=True,
    )
    with torch.no_grad():
        output = model.generate(input_ids=prompt, generation_config=generation)
        completions = output.sequences[:, prompt.shape[1] :]
        # 生成器返回每步的词表分数。这里只保留实际抽中 token 的 logprob。
        old_logprobs = torch.stack(
            [
                score.float().log_softmax(dim=-1).gather(1, token_ids[:, None]).squeeze(1)
                for score, token_ids in zip(output.scores, completions.T, strict=True)
            ],
            dim=1,
        )

    rollouts = []
    for tokens, logprobs in zip(completions, old_logprobs, strict=True):
        ends = (tokens == eos).nonzero(as_tuple=True)[0]
        length = int(ends[0]) + 1 if len(ends) else len(tokens)
        tokens = tokens[:length]
        text = tokenizer.decode(tokens.tolist(), skip_special_tokens=True)
        rollouts.append(Rollout(tokens, logprobs[:length], text, grade_answer(text, reference)))
    return rollouts


def completion_logprobs(model, prompt, completion):
    import torch

    # 输入比完整序列少最后一个 token，每个位置预测下一个 token。
    # 末尾 len(completion) 个位置恰好对齐所有回答 token，prompt 不计入 loss。
    inputs = torch.cat((prompt, completion[None, :-1]), dim=1)
    logits = model(
        input_ids=inputs, use_cache=False, logits_to_keep=len(completion)
    ).logits[0]
    return logits.float().log_softmax(dim=-1).gather(1, completion[:, None]).squeeze(1)


def group_advantages(rollouts, algorithm, max_tokens):
    rewards = [sample.reward for sample in rollouts]
    if algorithm == "dapo":
        buffer = max(1, max_tokens // 4)
        rewards = [
            2 * sample.reward - 1 - max(0, len(sample.tokens) - (max_tokens - buffer)) / buffer
            for sample in rollouts
        ]
    center = mean(rewards)
    scale = 1.0 if algorithm == "grpo" else stdev(rewards) + 1e-8
    return rewards, [(reward - center) / scale for reward in rewards]


def policy_loss(log_ratio, advantage, algorithm, normalization):
    import torch

    if algorithm == "grpo":
        return -(log_ratio.exp() * advantage).sum() / normalization, 0, log_ratio.numel()
    if algorithm == "gspo":
        # 先对 log ratio 取均值，再求指数，相当于 token ratio 的几何均值。
        ratio = log_ratio.mean().exp()
        clipped_ratio = ratio.clamp(0.9997, 1.0004)
    else:
        ratio = log_ratio.exp()
        clipped_ratio = ratio.clamp(0.8, 1.28)
    objective = ratio * advantage
    clipped_objective = clipped_ratio * advantage
    clip_count = int((clipped_objective.detach() < objective.detach()).sum())
    loss = -torch.minimum(objective, clipped_objective).sum() / normalization
    return loss, clip_count, ratio.numel()


def train_step(model, tokenizer, optimizer, rows, group_size, max_tokens, *,
               algorithm="grpo", target_groups=None):
    import torch

    started = time.monotonic()
    rewards = []
    lengths = []
    training_samples = []
    examples = []
    degenerate_groups = 0
    effective_groups = 0
    length_penalties = []

    # 先用同一份权重完成整批采样，再做一次 optimizer.step()。
    for row in rows:
        prompt = build_prompt(tokenizer, row["question"])
        rollouts = sample_group(model, tokenizer, prompt, row["answer"], group_size, max_tokens)
        group_mean = mean(rollout.reward for rollout in rollouts)
        rewards.append(group_mean)
        lengths.extend(len(rollout.tokens) for rollout in rollouts)
        if group_mean in (0.0, 1.0):
            degenerate_groups += 1
            continue
        shaped_rewards, advantages = group_advantages(rollouts, algorithm, max_tokens)
        if algorithm == "dapo":
            length_penalties.extend(
                shaped - (2 * sample.reward - 1)
                for sample, shaped in zip(rollouts, shaped_rewards, strict=True)
            )
        effective_groups += 1
        training_samples.extend(
            (prompt, rollout, advantage)
            for rollout, advantage in zip(rollouts, advantages, strict=True)
        )
        if not examples:
            examples = [
                {
                    "question": row["question"],
                    "reference": row["answer"].rsplit("####", 1)[1].strip(),
                    "answer": rollout.text,
                    "reward": rollout.reward,
                    "shaped_reward": shaped_reward,
                    "advantage": advantage,
                }
                for rollout, shaped_reward, advantage in zip(
                    rollouts, shaped_rewards, advantages, strict=True
                )
            ]
        if effective_groups == target_groups:
            break

    train_tokens = sum(len(rollout.tokens) for _, rollout, _ in training_samples)
    loss_mean = None
    max_logprob_delta = None
    clip_fraction = None
    grad_norm = None
    if train_tokens:
        checkpointing = bool(getattr(model, "is_gradient_checkpointing", False))
        if checkpointing:
            model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_mean = 0.0
        max_logprob_delta = 0.0
        normalization = len(lengths) if algorithm == "gspo" else train_tokens
        clip_count = 0
        ratio_count = 0
        for prompt, rollout, advantage in training_samples:
            new_logprobs = completion_logprobs(model, prompt, rollout.tokens)
            log_ratio = new_logprobs - rollout.old_logprobs
            loss, clipped, ratios = policy_loss(log_ratio, advantage, algorithm, normalization)
            loss.backward()
            loss_mean += loss.detach().item()
            max_logprob_delta = max(max_logprob_delta, log_ratio.detach().abs().max().item())
            clip_count += clipped
            ratio_count += ratios
        grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        grad_norm = torch.nn.utils.get_total_norm(grads, error_if_nonfinite=True).item()
        if grad_norm > 0:
            optimizer.step()
        if checkpointing:
            model.eval()
        clip_fraction = clip_count / ratio_count

    return {
        "reward": mean(rewards),
        "degenerate_fraction": degenerate_groups / len(rewards),
        "candidate_groups": len(rewards),
        "effective_groups": effective_groups,
        "mean_completion_tokens": mean(lengths),
        "completion_limit_fraction": sum(length >= max_tokens for length in lengths) / len(lengths),
        "mean_length_penalty": mean(length_penalties) if length_penalties else None,
        "train_tokens": train_tokens,
        "loss_mean": loss_mean,
        "max_abs_logprob_delta": max_logprob_delta,
        "clip_fraction": clip_fraction,
        "grad_norm": grad_norm,
        "optimizer_step": grad_norm is not None and grad_norm > 0,
        "seconds": round(time.monotonic() - started, 2),
        "examples": examples,
    }


def evaluate(model, tokenizer, rows, max_tokens, *, capture_examples=False):
    import torch
    from transformers import GenerationConfig

    generation = GenerationConfig(
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        max_new_tokens=max_tokens,
        use_cache=True,
    )
    with torch.no_grad():
        correct = 0
        truncated = 0
        examples = []
        outcomes = []
        for row in rows:
            prompt = build_prompt(tokenizer, row["question"])
            output = model.generate(input_ids=prompt, generation_config=generation)
            tokens = output[0, prompt.shape[1] :].tolist()
            hit_limit = len(tokens) == max_tokens and tokens[-1] != tokenizer.eos_token_id
            truncated += hit_limit
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            matched = bool(grade_answer(text, row["answer"]))
            correct += matched
            if capture_examples:
                outcomes.append({"correct": matched, "truncated": hit_limit})
                if len(examples) < 3:
                    examples.append({"question": row["question"], "reference": row["answer"],
                                     "answer": text, "correct": matched, "truncated": hit_limit})
    result = {"correct": correct, "total": len(rows), "truncated": truncated}
    if capture_examples:
        result["examples"] = examples
        result["outcomes"] = outcomes
    return result
