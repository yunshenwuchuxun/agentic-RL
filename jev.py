"""带多字段标签位置掩码的 Jev 决策微调。"""

import json
import string


SYMBOLS = string.ascii_uppercase + string.ascii_lowercase + string.digits
DATASET = "LocalLLaMA/typed-decisions"
REVISION = "93e940ed20f3671d74b4bdc15e49050355fa397a"


def options(question):
    criteria = question.get("criteria")
    if question["type"] == "noul":
        criteria = criteria or {"false": "No", "true": "Yes"}
    if isinstance(criteria, list):
        return [(str(index), str(description)) for index, description in enumerate(criteria)]
    return [(str(value), str(description)) for value, description in criteria.items()]


def normalize_label(value, kind):
    label = str(value)
    if kind == "noul":
        return str(label.lower() in {"true", "yes", "1"}).lower()
    return label


def encode_record(tokenizer, row):
    questions = json.loads(row["questions"])
    gold = json.loads(row["gold"])
    schema = []
    fields = []
    for key, question in questions.items():
        kind = question["type"]
        choices = options(question)
        if not choices or len(choices) > len(SYMBOLS):
            raise ValueError(f"Unsupported choice count for {key}")
        values = [normalize_label(value, kind) for value, _ in choices]
        correct = values.index(normalize_label(gold[key]["label"], kind))
        symbols = SYMBOLS[:len(values)]
        schema.append(f"{key}: {question['instructions']}")
        schema.extend(f"{symbol} = {value}: {description}" for symbol, (value, description)
                      in zip(symbols, choices, strict=True))
        token_ids = [tokenizer.encode(symbol, add_special_tokens=False) for symbol in symbols]
        if any(len(ids) != 1 for ids in token_ids):
            raise ValueError("Decision symbols must each be a single token")
        fields.append({"key": key, "options": choices, "correct": correct,
                       "token_ids": [ids[0] for ids in token_ids]})

    prompt = tokenizer.apply_chat_template([
        {"role": "system", "content": "Fill every JSON field with exactly one listed answer symbol."},
        {"role": "user", "content": f"State:\n{row['state']}\nFields:\n" + "\n".join(schema)},
    ], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    # 先拼接答案骨架，每个字段的占位符都在独立的 token 边界上。
    for index, field in enumerate(fields):
        prefix = '{\n' if index == 0 else ',\n'
        prefix += json.dumps(field["key"], ensure_ascii=False) + ': "'
        ids.extend(tokenizer.encode(prefix, add_special_tokens=False))
        field["position"] = len(ids) - 1
        ids.extend(tokenizer.encode('decision"', add_special_tokens=False))
    ids.extend(tokenizer.encode("\n}", add_special_tokens=False))
    return {"id": row["id"], "input_ids": ids, "fields": fields}


def decision_logits(model, example):
    import torch

    ids = torch.tensor([example["input_ids"]], device="cuda")
    positions = torch.tensor([field["position"] for field in example["fields"]], device="cuda")
    return model(input_ids=ids, use_cache=False, logits_to_keep=positions).logits[0].float()


def evaluate(model, examples):
    import torch

    correct = total = 0
    confidence_sum = negative_log_likelihood = 0.0
    samples, outcomes = [], []
    with torch.no_grad():
        for example in examples:
            logits = decision_logits(model, example)
            fields = []
            field_outcomes = []
            for field, scores in zip(example["fields"], logits, strict=True):
                log_probs = scores[field["token_ids"]].log_softmax(dim=0)
                selected = int(log_probs.argmax())
                matched = selected == field["correct"]
                confidence = log_probs[selected].exp().item()
                correct += matched
                total += 1
                confidence_sum += confidence
                negative_log_likelihood -= log_probs[field["correct"]].item()
                field_outcomes.append({"field": field["key"], "correct": matched, "confidence": confidence})
                fields.append({"field": field["key"], "selected": field["options"][selected],
                               "reference": field["options"][field["correct"]]})
            outcomes.append(field_outcomes)
            if len(samples) < 3:
                samples.append({"id": example["id"], "decisions": fields})
    return {"correct": correct, "total": total, "examples": samples, "outcomes": outcomes,
            "mean_confidence": confidence_sum / total if total else None,
            "mean_negative_log_likelihood": negative_log_likelihood / total if total else None}


def train_step(model, optimizer, examples):
    import torch
    import torch.nn.functional as F

    fields = sum(len(example["fields"]) for example in examples)
    optimizer.zero_grad(set_to_none=True)
    loss_mean = 0.0
    for example in examples:
        logits = decision_logits(model, example)
        targets = torch.tensor([field["token_ids"][field["correct"]] for field in example["fields"]], device="cuda")
        loss = F.cross_entropy(logits, targets, reduction="sum") / fields
        loss.backward()
        loss_mean += loss.detach().item()
    grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    grad_norm = torch.nn.utils.get_total_norm(grads, error_if_nonfinite=True).item()
    if grad_norm:
        optimizer.step()
    return {"train_tokens": fields, "grad_norm": grad_norm,
            "loss_mean": loss_mean, "optimizer_step": bool(grad_norm)}
