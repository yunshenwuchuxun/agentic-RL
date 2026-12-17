"""Search-R1 与 ReTool 的小规模多轮轨迹训练。"""

import ast
import math
import operator
import re
import time
from dataclasses import dataclass
from statistics import mean

import grpo


TOOL_TAG = {"search-r1": "search", "retool": "python"}
TOOL_INSTRUCTION = {
    "search-r1": "Search the Wikipedia passages by writing <search>query</search>. "
                 "A tool result will arrive in the next message. Keep the final answer short.",
    "retool": "Before answering, call the Python math tool. For example, to add 17 and 6, write "
              "<python>print(17 + 6)</python> and wait for the result. Use arithmetic assignments "
              "and print in the tool, with no Markdown code fences.",
}
BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
FUNCTIONS = {"abs": abs, "round": round, "min": min, "max": max}


@dataclass
class Turn:
    prompt: object
    tokens: object
    old_logprobs: object


def wiki_search(query, context):
    """在与该题配对的真实 Wikipedia 段落中检索标题和正文。"""
    terms = set(re.findall(r"\w+", query.lower()))
    passages = list(zip(context["title"], context["sentences"], strict=True))

    def score(passage):
        title, sentences = passage
        title_words = set(re.findall(r"\w+", title.lower()))
        body_words = set(re.findall(r"\w+", " ".join(sentences).lower()))
        return 3 * len(terms & title_words) + len(terms & body_words)

    best = sorted(passages, key=score, reverse=True)[:2]
    return "\n\n".join(f"{title}: {' '.join(sentences)[:650]}" for title, sentences in best if score((title, sentences))) or "No matching passage."


def evaluate_arithmetic(expression, variables):
    if isinstance(expression, ast.Constant) and type(expression.value) in (int, float):
        value = expression.value
    elif isinstance(expression, ast.Name):
        value = variables[expression.id]
    elif isinstance(expression, ast.UnaryOp) and isinstance(expression.op, (ast.UAdd, ast.USub)):
        value = evaluate_arithmetic(expression.operand, variables)
        value = -value if isinstance(expression.op, ast.USub) else value
    elif isinstance(expression, ast.BinOp) and type(expression.op) in BINOPS:
        left = evaluate_arithmetic(expression.left, variables)
        right = evaluate_arithmetic(expression.right, variables)
        if isinstance(expression.op, ast.Pow) and abs(right) > 8:
            raise ValueError("Exponent out of range")
        value = BINOPS[type(expression.op)](left, right)
    elif isinstance(expression, ast.Call) and isinstance(expression.func, ast.Name) and not expression.keywords:
        function = FUNCTIONS[expression.func.id]
        arguments = [evaluate_arithmetic(arg, variables) for arg in expression.args]
        value = function(*arguments)
    else:
        raise ValueError("Unsupported Python arithmetic")
    if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 10**12:
        raise ValueError("Result out of range")
    return value


def python_arithmetic(code):
    """解析浅层 Python 算术子集，支持赋值和 print。"""
    try:
        if len(code) > 800:
            raise ValueError("Code is too long")
        tree = ast.parse(code.strip())
        variables, output = {}, []
        for statement in tree.body:
            if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Name)):
                variables[statement.targets[0].id] = evaluate_arithmetic(statement.value, variables)
            elif (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
                  and isinstance(statement.value.func, ast.Name) and statement.value.func.id == "print"
                  and not statement.value.keywords):
                output.append(" ".join(str(evaluate_arithmetic(arg, variables)) for arg in statement.value.args))
            else:
                raise ValueError("Only arithmetic assignments and print are supported")
        if not output:
            raise ValueError("Call print to return the result")
        return "\n".join(output), True
    except (ArithmeticError, KeyError, SyntaxError, TypeError, ValueError, RecursionError) as error:
        return f"Arithmetic tool error: {error}", False


def search_answer(answer):
    words = re.findall(r"\w+", answer.lower())
    return " ".join(word for word in words if word not in {"a", "an", "the"})


def grade(task, text, reference):
    if task == "retool":
        correct = bool(grpo.grade_answer(text, reference))
        return (1.0 if correct else -1.0), correct
    matches = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if not matches or not search_answer(matches[-1]):
        return -0.1, False
    correct = search_answer(matches[-1]) == search_answer(reference)
    return float(correct), correct


def rollout(model, tokenizer, task, row, max_tokens, max_calls, *, training):
    import torch
    from transformers import GenerationConfig

    tag = TOOL_TAG[task]
    answer_format = (
        "Finish with the exact final answer inside <answer> and </answer>."
        if task == "search-r1" else r"Finish with the exact numerical result in \boxed{...}."
    )
    instruction = (TOOL_INSTRUCTION[task] + " " if max_calls else "Answer directly. ") + answer_format
    messages = [{"role": "system", "content": instruction}]
    if task == "retool" and max_calls:
        messages.extend([
            {"role": "user", "content": "What is 17 plus 6?"},
            {"role": "assistant", "content": "<python>print(17 + 6)</python>"},
            {"role": "user", "content": "<tool_result>\n23\n</tool_result>\nGive your final answer now."},
            {"role": "assistant", "content": r"\boxed{23}"},
        ])
    messages.append({"role": "user", "content": row["question"]})
    turns, trace = [], []
    calls = successful_calls = 0
    while True:
        tool_available = calls < max_calls
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        # 算术格式先约束第一个标签。模型负责生成可执行的表达式和最终答案。
        prefix = "<python>" if task == "retool" and max_calls and not calls else ""
        prompt = torch.tensor([tokenizer.encode(prompt_text + prefix, add_special_tokens=False)], device="cuda")
        config = GenerationConfig(
            do_sample=training,
            top_k=0 if training else None,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            max_new_tokens=max_tokens,
            stop_strings=[f"</{tag}>"] if tool_available else None,
            return_dict_in_generate=True,
            output_scores=training,
        )
        with torch.no_grad():
            output = model.generate(input_ids=prompt, generation_config=config, tokenizer=tokenizer)
            tokens = output.sequences[0, prompt.shape[1]:]
            if training:
                logprobs = torch.stack([
                    score[0].float().log_softmax(dim=-1)[token]
                    for score, token in zip(output.scores, tokens, strict=True)
                ])
                turns.append(Turn(prompt, tokens, logprobs))
        text = prefix + tokenizer.decode(tokens.tolist(), skip_special_tokens=True)
        trace.append({"role": "assistant", "content": text, "tokens": len(tokens), "preset_prefix": prefix})
        call = re.search(fr"<{tag}>(.*?)</{tag}>", text, re.DOTALL) if tool_available else None
        if not call and not prefix:
            reward, correct = grade(task, text, row["answer"])
            return turns, {
                "question": row["question"], "reference": row["answer"], "trace": trace,
                "reward": reward, "correct": correct, "tool_calls": calls,
                "successful_tool_calls": successful_calls,
            }

        argument = (call[1] if call else text[len(prefix):]).strip()
        argument = re.sub(r"^```(?:python)?\s*|\s*```$", "", argument).strip()
        if task == "search-r1":
            observation = wiki_search(argument, row["context"])
            success = observation != "No matching passage."
        else:
            observation, success = python_arithmetic(argument)
        calls += 1
        successful_calls += int(success)
        trace.append({"role": "tool", "content": observation, "included_in_loss": False})
        messages.append({"role": "assistant", "content": text})
        followup = "Give your final answer now in at most one sentence." if calls == max_calls else "Continue from this result."
        messages.append({"role": "user", "content": f"<tool_result>\n{observation}\n</tool_result>\n{followup}"})


def evaluate(model, tokenizer, task, rows, max_tokens, max_calls):
    examples = [rollout(model, tokenizer, task, row, max_tokens, max_calls, training=False)[1] for row in rows]
    outcome_keys = ("correct", "tool_calls", "successful_tool_calls")
    return {
        "correct": sum(example["correct"] for example in examples), "total": len(examples),
        "tool_calls": sum(example["tool_calls"] for example in examples),
        "successful_tool_calls": sum(example["successful_tool_calls"] for example in examples),
        "examples": examples[:1],
        "outcomes": [{key: example[key] for key in outcome_keys} for example in examples],
    }


def train_step(model, tokenizer, optimizer, task, rows, group_size, max_tokens, max_calls):
    import torch

    started = time.monotonic()
    active, episodes = [], []
    for row in rows:
        group = [rollout(model, tokenizer, task, row, max_tokens, max_calls, training=True)
                 for _ in range(group_size)]
        average = mean(example["reward"] for _, example in group)
        for turns, example in group:
            advantage = example["reward"] - average
            example["advantage"] = advantage
            episodes.append(example)
            if advantage:
                active.extend((turn, advantage) for turn in turns)

    train_tokens = sum(len(turn.tokens) for turn, _ in active)
    checkpointing = bool(active and getattr(model, "is_gradient_checkpointing", False))
    if checkpointing:
        model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_mean = 0.0
    for turn, advantage in active:
        # 每轮单独计分，工具返回只出现在下一轮 prompt 中。
        log_ratio = grpo.completion_logprobs(model, turn.prompt, turn.tokens) - turn.old_logprobs
        loss, _, _ = grpo.policy_loss(log_ratio, advantage, "grpo", train_tokens)
        loss.backward()
        loss_mean += loss.detach().item()
    grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    grad_norm = torch.nn.utils.get_total_norm(grads, error_if_nonfinite=True).item() if grads else 0.0
    if grad_norm:
        optimizer.step()
    if checkpointing:
        model.eval()
    selected = sorted(episodes, key=lambda episode: (bool(episode["tool_calls"]), episode["correct"]), reverse=True)
    return {
        "reward": mean(episode["reward"] for episode in episodes),
        "correct": sum(episode["correct"] for episode in episodes), "episodes": len(episodes),
        "tool_calls": sum(episode["tool_calls"] for episode in episodes),
        "successful_tool_calls": sum(episode["successful_tool_calls"] for episode in episodes),
        "effective_tool_episodes": sum(
            bool(episode["advantage"] and episode["successful_tool_calls"]) for episode in episodes
        ),
        "train_tokens": train_tokens, "optimizer_step": bool(grad_norm), "grad_norm": grad_norm,
        "loss_mean": loss_mean if train_tokens else None,
        "seconds": round(time.monotonic() - started, 2), "examples": selected[:2],
    }
