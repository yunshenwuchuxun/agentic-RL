"""图文策略、GeoQA GRPO 与 Spec-o3 光谱绘图工具。"""

from io import BytesIO
import json
from pathlib import Path
import re
from statistics import mean
import string

import distillation
import grpo
from math_data import parquet_batches, read_rows


GEO = ("hz2475/geoQA", "8a6614c6936e36c899a82033c9ff673028e14a01")
SPEC_SFT = ("Maxwell-Jia/Spec-o3-ColdStartSFT", "7ea73e408ffe6a0b25e5f738e517a71217eb7fbc")
SPEC = ("Maxwell-Jia/SpecVI-Bench", "0e003e00ac128c665acd702af3dc0992c4161637")


def image_bytes(data):
    from PIL import Image

    image = Image.open(BytesIO(data)).convert("RGB")
    image.thumbnail((640, 480))
    return image


def user_message(question, image):
    return {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}


def image_prompt(processor, messages, prefix=""):
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    images = [content["image"] for message in messages for content in message["content"] if content["type"] == "image"]
    inputs = processor(text=[prompt + prefix], images=images, return_tensors="pt", add_special_tokens=False)
    return {key: value.cuda() for key, value in inputs.items()}


def logprobs(model, prompt, completion):
    import torch

    extension = completion.shape[0] - 1
    inputs = dict(prompt)
    inputs["input_ids"] = torch.cat((inputs["input_ids"], completion[None, :-1]), dim=1)
    for key, fill in (("attention_mask", 1), ("mm_token_type_ids", 0)):
        if key in inputs:
            inputs[key] = torch.nn.functional.pad(inputs[key], (0, extension), value=fill)
    scores = model(**inputs, use_cache=False, logits_to_keep=len(completion)).logits[0].float()
    return scores.log_softmax(dim=-1).gather(1, completion[:, None]).squeeze(1)


def sample(model, processor, prompt, max_tokens, training, stop=None):
    import torch
    from transformers import GenerationConfig

    tokenizer = processor.tokenizer
    config = GenerationConfig(do_sample=training, temperature=1.15 if training else None,
                              top_k=0 if training else None, stop_strings=[stop] if stop else None,
                              eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                              max_new_tokens=max_tokens, use_cache=True)
    with torch.no_grad():
        sequence = model.generate(**prompt, generation_config=config, tokenizer=tokenizer)
        tokens = sequence[0, prompt["input_ids"].shape[-1]:]
        old = logprobs(model, prompt, tokens) if training else None
    return tokens, old, tokenizer.decode(tokens.tolist(), skip_special_tokens=True)


def geo_rows(steps, offset):
    train, test = [], []
    columns = ["subject", "choices", "label", "id", "original_split", "image"]
    skipped = 0
    for batch in parquet_batches(*GEO, "data/train-00000-of-00001-2c0c8608af7b8cf8.parquet", columns):
        for row in batch.to_pylist():
            if row["original_split"] not in {"train", "test"}:
                continue
            targets = train if row["original_split"] == "train" else test
            if targets is train and skipped < offset:
                skipped += 1
                continue
            if len(targets) >= (steps if targets is train else 3) or not row["image"]["bytes"]:
                continue
            choices = "\n".join(f"{letter}. {choice}" for letter, choice in zip(string.ascii_uppercase, row["choices"]))
            question = row["subject"] + "\n" + choices + "\n只输出一个选项字母，格式如 " + r"\boxed{A}。"
            targets.append({"id": row["id"], "question": question,
                "answer": string.ascii_uppercase[row["label"]], "image": row["image"]["bytes"]})
            if len(train) == steps and len(test) == 3:
                return train, test
    raise ValueError(f"GeoQA split has {len(train)} selected training and {len(test)} test records")


def geo_rollout(model, processor, row, max_tokens, training, answer_prefix=False):
    prefix = r"\boxed{" if answer_prefix else ""
    prompt = image_prompt(processor, [user_message(row["question"], image_bytes(row["image"]))], prefix)
    tokens, old, suffix = sample(model, processor, prompt, min(12, max_tokens) if answer_prefix else max_tokens,
                                 training, "}" if answer_prefix else None)
    text = prefix + suffix
    correct = distillation.grade(text, row["answer"])
    return [(prompt, tokens, old)], {"question_id": row["id"], "answer": text, "reference": row["answer"],
                                     "correct": correct, "reward": float(correct),
                                     "image_grid_thw": prompt["image_grid_thw"].tolist()}


def hub_file(source, filename):
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(source[0], filename, repo_type="dataset", revision=source[1]))


def spec_rows(split, size, offset):
    columns = ["images", "prompt", "reward_model", "extra_info"]
    raw = read_rows(*SPEC, f"data/{split}_cv.parquet", columns, size, offset)
    return [{"id": row["extra_info"]["index"], "name": row["extra_info"]["name"], "image": row["images"][0]["bytes"],
             "question": next(m["content"] for m in row["prompt"] if m["role"] == "user").replace("<image>", "").strip(),
             "answer": str(row["reward_model"]["ground_truth"]),
             "spectrum": row["extra_info"]["tools_kwargs"]["spectral_visualization_tool"]["create_kwargs"]} for row in raw]


def spec_sft(model, processor, optimizer, offset):
    import torch

    raw = json.loads(hub_file(SPEC_SFT, "train_sharegpt.json").read_text())
    history = []
    model.train()
    for row in raw[offset:offset + 3]:
        question = next(m["value"] for m in row["conversations"] if m["from"] == "human").replace("<image>", "").strip()
        image = image_bytes(hub_file(SPEC_SFT, row["images"][0]).read_bytes())
        prompt = image_prompt(processor, [user_message(question, image)])
        answer = r"\boxed{" + row["ground_truth"] + "}"
        tokenizer = processor.tokenizer
        tokens = torch.tensor(tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id], device="cuda")
        loss = -logprobs(model, prompt, tokens).mean()
        grad = distillation.update(model, optimizer, loss)
        history.append({"source": row["source_name"], "loss": loss.detach().item(), "gradient": grad})
    model.eval()
    return history


def plot_spectrum(spectrum, low, high):
    import numpy as np
    from matplotlib.figure import Figure

    wavelength = np.asarray(spectrum["wavelength"])
    flux = np.asarray(spectrum["flux"])
    wavelength = wavelength / (1 + (spectrum.get("redshift") or 0.0))
    selected = (wavelength >= low) & (wavelength <= high)
    if not selected.any():
        return None
    figure = Figure(figsize=(5, 2.5))
    axes = figure.subplots()
    axes.plot(wavelength[selected], flux[selected], color="navy", linewidth=0.8)
    axes.set(xlabel="Wavelength (Å)", ylabel="Flux", title=f"{low:g}–{high:g} Å")
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=90)
    return image_bytes(buffer.getvalue())


def spec_rollout(model, processor, row, max_tokens, training, answer_prefix=False):
    instructions = "\nFirst choose a zoom interval in Angstroms using <zoom>lower,upper</zoom>."
    messages = [user_message(row["question"] + instructions, image_bytes(row["image"]))]
    prompt = image_prompt(processor, messages, "<zoom>")
    tokens, old, text = sample(model, processor, prompt, 40, training, "</zoom>")
    numbers = re.search(r"\s*(\d+(?:\.\d+)?)[, ]+(\d+(?:\.\d+)?)", text)
    zoom = sorted(map(float, numbers.groups())) if numbers else []
    image = plot_spectrum(row["spectrum"], *zoom) if zoom else None
    tool = {"requested_zoom": zoom, "generated_image": image is not None, "included_in_loss": False}
    messages.append({"role": "assistant", "content": [{"type": "text", "text": "<zoom>" + text}]})
    instruction = r"Give only the final classification in \boxed{...}."
    if image is None:
        messages.append({"role": "user", "content": [{"type": "text", "text": "Zoom returned no data. " + instruction}]})
    else:
        messages.append(user_message(instruction, image))
    prefix = r"\boxed{" if answer_prefix else ""
    followup = image_prompt(processor, messages, prefix)
    completion, logp, answer = sample(model, processor, followup, min(12, max_tokens) if answer_prefix else max_tokens,
                                      training, "}" if answer_prefix else None)
    answer = prefix + answer
    correct = distillation.grade(answer.upper().replace("\\BOXED", "\\boxed"), row["answer"].upper())
    metrics = {"question_id": row["id"], "answer": answer, "reference": row["answer"], "tool": tool,
               "correct": correct, "reward": float(correct) + 0.05 * tool["generated_image"]}
    return [(prompt, tokens, old), (followup, completion, logp)], metrics


def run(task, model, processor, optimizer, output, steps, offset, max_tokens, group_size, answer_prefix=False):
    import torch

    is_geo = task == "vision-grpo"
    def rollout(row, training):
        if is_geo:
            return geo_rollout(model, processor, row, max_tokens, training, answer_prefix)
        return spec_rollout(model, processor, row, max_tokens, training, answer_prefix)
    warmup = []
    if is_geo:
        train, test = geo_rows(steps, offset)
    else:
        train = spec_rows("train", steps, offset)
        warmup = spec_sft(model, processor, optimizer, offset)
        print(f"Spec-o3 SFT: {sum(row['gradient'] > 0 for row in warmup)} updates", flush=True)
        used_sources = {row["source"] for row in warmup} | {row["name"] for row in train}
        test = [row for row in spec_rows("test", 12, offset) if row["name"] not in used_sources][:2]
        if len(test) != 2:
            raise ValueError("Could not find two disjoint spectra for validation")
        model.save_pretrained(output / "sft_adapter")

    def evaluate():
        examples = [rollout(row, False)[1] for row in test]
        return {"correct": sum(row["correct"] for row in examples), "total": len(test), "examples": examples}

    before = evaluate()
    print(f"{task} fixed evaluation before: {before['correct']}/{before['total']}", flush=True)
    history, samples = [], []
    for row in train:
        group = [rollout(row, True) for _ in range(group_size)]
        average = mean(record["reward"] for _, record in group)
        tokens = sum(len(ids) for turns, r in group if r["reward"] != average for _, ids, _ in turns)
        grad = 0.0
        if tokens:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for turns, record in group:
                advantage = record["reward"] - average
                if advantage:
                    for prompt, ids, old in turns:
                        ratio = logprobs(model, prompt, ids) - old
                        grpo.policy_loss(ratio, advantage, "grpo", tokens)[0].backward()
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            grad = torch.nn.utils.get_total_norm(gradients, error_if_nonfinite=True).item()
            if grad:
                optimizer.step()
            model.eval()
        history.append({"optimizer_step": bool(grad), "grad_norm": grad, "train_tokens": tokens,
                        "group_rewards": [record["reward"] for _, record in group]})
        if not samples or grad and len(samples) < group_size * 2:
            samples.extend(record for _, record in group)
        print(f"{task} group {len(history)}: reward={average:.3f}, gradient={grad:.4f}", flush=True)

    after = evaluate()
    updates = sum(step["optimizer_step"] for step in history)
    if updates:
        model.save_pretrained(output / "adapter")
    return {"optimizer_steps": updates, "history": history, "sft_history": warmup, "adapter": "adapter" if updates else None,
            "data_sources": [GEO] if is_geo else [SPEC_SFT, SPEC], "eval_before": before, "eval_after": after,
            "examples": samples + after["examples"]}
