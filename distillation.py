"""Modal 上的 OPD、OPSD 和医疗蒸馏小规模复现。"""

from contextlib import nullcontext
import json
from pathlib import Path
from statistics import mean

import grpo
from math_data import AIME, AIME_REVISION, read_rows


OPSD = ("siyanzhao/Openthoughts_math_30k_opsd", "1f33e9dc2e8a1c639ca74f8024ad4a9f1f5eae62")
DEEP = ("zwhe99/DeepMath-103K", "5cf055d1fe3d7a2eb19719ac020211469736ae44")
MEDICAL = ("FreedomIntelligence/medical-o1-reasoning-SFT", "fc2c9e8a37b38f38da6d449564a8c350b244aef4")
MEDQA = ("bigbio/med_qa", "484a6c066fe8e75c83edea0c88b5169316714fcd")
CEVAL = ("ceval/ceval-exam", "617524a00b307ff6f9933702f724131fe12ca7ce")
MEDQA_SPLIT = "med_qa_zh_4options_source"


def render(tokenizer, question, context=None):
    import torch

    messages = [{"role": "user", "content": question}]
    if context:
        messages[0]["content"] += "\n\nReference solution, for checking your reasoning:\n" + context
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return torch.tensor([tokenizer.encode(text, add_special_tokens=False)], device="cuda")


def generate(model, tokenizer, prompt, max_tokens, *, sampling):
    import torch
    from transformers import GenerationConfig

    config = GenerationConfig(do_sample=sampling, top_k=0 if sampling else None,
                              eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                              max_new_tokens=max_tokens, use_cache=True)
    with torch.no_grad():
        return model.generate(input_ids=prompt, generation_config=config)[0, prompt.shape[-1]:]


def math_row(question, answer):
    return {"question": question + "\nGive your final answer in " + r"\boxed{...}.", "answer": str(answer)}


def choice_row(question, options, answer):
    prompt = question + "\n" + "\n".join(f"{key}. {value}" for key, value in options.items())
    return math_row(prompt + "\n请在方框里只填选项字母。", answer)


def dataset(task, steps, start):
    if task == "opsd":
        train = read_rows(*OPSD, "data/train-00000-of-00002.parquet", ["problem", "solution", "Answer"], steps, start)
        test = read_rows(AIME, AIME_REVISION, "data/train-00000-of-00001-243207c6c994e1bd.parquet",
                         ["problem", "answer"], 3, 4)
        rows = [dict(math_row(row["problem"], row["Answer"]), privileged=(row["solution"] or "")[-4200:]) for row in train]
        return rows, [], {"aime25": [math_row(r["problem"], r["answer"]) for r in test]}, [OPSD, (AIME, AIME_REVISION)]
    if task == "general-opd":
        filename = "data/train-00000-of-00010.parquet"
        keys = ["question", "final_answer", "r1_solution_1"]
        raw = read_rows(*DEEP, filename, keys, steps + 3, start)
        test = read_rows(*DEEP, "data/train-00001-of-00010.parquet", keys[:2], 3)
        rows = [math_row(r["question"], r["final_answer"]) for r in raw]
        targets = [dict(row, solution=str(source["r1_solution_1"] or "")) for row, source in zip(rows[:3], raw[:3], strict=True)]
        return rows[3:], targets, {"deepmath": [math_row(r["question"], r["final_answer"]) for r in test]}, [DEEP]

    from huggingface_hub import hf_hub_download

    data = hf_hub_download(MEDICAL[0], "medical_o1_sft_Chinese.json", repo_type="dataset", revision=MEDICAL[1])
    source = json.loads(Path(data).read_text(encoding="utf-8"))
    teacher = [{"question": row["Question"], "solution": row["Complex_CoT"], "answer": row["Response"]}
               for row in source[start:start + 4]]
    def medqa(split, size, offset=0):
        rows = read_rows(*MEDQA, f"{MEDQA_SPLIT}/{split}-00000-of-00001.parquet", ["question", "options", "answer_idx"], size, offset)
        return [choice_row(r["question"], {o["key"]: o["value"] for o in r["options"]}, r["answer_idx"]) for r in rows]

    ceval = read_rows(*CEVAL, "logic/val-00000-of-00001.parquet", ["question", "A", "B", "C", "D", "answer"], 3)
    return medqa("train", steps, 32 + start), teacher, {
        "medqa-zh": medqa("test", 3),
        "ceval-logic": [choice_row(r["question"], {key: r[key] for key in "ABCD"}, r["answer"]) for r in ceval],
    }, [MEDICAL, MEDQA, CEVAL]


def grade(text, expected):
    import re

    answers = re.findall(r"\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", text)
    if not answers:
        return False
    actual = "".join(answers[-1].split())
    expected = "".join(expected.split())
    return actual == expected or bool(grpo.grade_answer(r"\boxed{" + actual + "}", "#### " + expected))


def eval_sets(model, tokenizer, sets, max_tokens):
    results = {}
    for name, rows in sets.items():
        examples = []
        for row in rows:
            response = generate(model, tokenizer, render(tokenizer, row["question"]), max_tokens, sampling=False)
            answer = tokenizer.decode(response.tolist(), skip_special_tokens=True)
            examples.append({"question": row["question"], "answer": answer, "reference": row["answer"],
                             "correct": grade(answer, row["answer"]), "generated_tokens": len(response)})
        results[name] = {"correct": sum(sample["correct"] for sample in examples), "total": len(rows),
                         "examples": examples[:1]}
    return results


def update(model, optimizer, scores):
    import torch

    optimizer.zero_grad(set_to_none=True)
    scores.backward()
    params = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    grad = torch.nn.utils.get_total_norm(params, error_if_nonfinite=True).item()
    if grad:
        optimizer.step()
    return grad


def warm_teacher(model, tokenizer, optimizer, rows):
    import torch

    steps = []
    for row in rows:
        prompt = render(tokenizer, row["question"])
        rationale = tokenizer.encode(row["solution"], add_special_tokens=False)[:112]
        answer = tokenizer.encode("\nFinal answer: " + row["answer"], add_special_tokens=False)[:96]
        tokens = torch.tensor(rationale + answer + [tokenizer.eos_token_id], device="cuda")
        loss = -grpo.completion_logprobs(model, prompt, tokens).mean()
        grad = update(model, optimizer, loss)
        steps.append({"loss": loss.detach().item(), "gradient": grad, "train_tokens": len(tokens)})
    return steps


def train(task, model, tokenizer, optimizer, output, steps, offset, max_tokens):
    import torch

    rows, teacher_rows, test, sources = dataset(task, steps, offset)
    teacher_history = []
    learner = "default"
    teacher_path = None
    if teacher_rows:
        teacher_history = warm_teacher(model, tokenizer, optimizer, teacher_rows)
        teacher_path = output / "teacher"
        model.save_pretrained(teacher_path, selected_adapters=["default"])
        model.zero_grad(set_to_none=True)
        learner = "student"
        model.add_adapter(learner, model.peft_config["default"])
        model.set_adapter(learner)
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=4e-5, betas=(0.9, 0.95))

    before = eval_sets(model, tokenizer, test, max_tokens)
    history = []
    for row in rows:
        prompt = render(tokenizer, row["question"])
        teacher_prompt = render(tokenizer, row["question"], row.get("privileged"))
        tokens = generate(model, tokenizer, prompt, max_tokens, sampling=True)
        with torch.no_grad():
            old = grpo.completion_logprobs(model, prompt, tokens)
            if teacher_rows:
                model.set_adapter("default")
            with (nullcontext() if teacher_rows else model.disable_adapter()):
                teacher_logp = grpo.completion_logprobs(model, teacher_prompt, tokens)
            model.set_adapter(learner)
        advantages = (teacher_logp - old).detach()
        log_ratio = grpo.completion_logprobs(model, prompt, tokens) - old
        loss = -(log_ratio.exp() * advantages).mean()
        grad = update(model, optimizer, loss)
        step = {"optimizer_step": bool(grad), "grad_norm": grad, "train_tokens": len(tokens),
                "mean_teacher_minus_student_logp": mean(advantages.tolist()),
                "teacher_prefix_tokens": teacher_prompt.shape[-1], "student_prefix_tokens": prompt.shape[-1],
                "loss": loss.detach().item(), "question": row["question"],
                "completion": tokenizer.decode(tokens.tolist(), skip_special_tokens=True),
                "sampled_token_ids": tokens[:16].tolist(), "teacher_logprobs": teacher_logp[:16].tolist(),
                "student_logprobs": old[:16].tolist()}
        history.append(step)
        print(f"{task} step {len(history)}: tokens={len(tokens)}, grad={grad:.5f}", flush=True)

    after = eval_sets(model, tokenizer, test, max_tokens)
    if any(step["optimizer_step"] for step in history):
        model.save_pretrained(output / "adapter", selected_adapters=[learner])
    return {"history": history, "optimizer_steps": sum(step["optimizer_step"] for step in history),
            "teacher_history": teacher_history, "teacher_adapter": "teacher" if teacher_path else None,
            "adapter": "adapter" if learner == "default" else "adapter/student", "data_sources": sources,
            "eval_before": before, "eval_after": after, "examples": history[:2]}
