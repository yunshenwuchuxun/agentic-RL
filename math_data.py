"""GSM8K 与固定版本的 DAPO-Math/AIME25 小样本。"""

import re

import grpo


DAPO = "BytedTsinghua-SIA/DAPO-Math-17k"
DAPO_REVISION = "65877096c24ffa7abc4e4fa5edb95cf3413a5674"
AIME = "yentinglin/aime_2025"
AIME_REVISION = "6f71d77b0b89b9dabe07ab466c51df33f514df7f"


def parquet_batches(dataset, revision, filename, columns):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(dataset, filename, repo_type="dataset", revision=revision)
    yield from pq.ParquetFile(path).iter_batches(batch_size=128, columns=columns)


def read_rows(dataset, revision, filename, columns, size, offset=0):
    rows = []
    if not size:
        return rows
    for batch in parquet_batches(dataset, revision, filename, columns):
        if offset >= batch.num_rows:
            offset -= batch.num_rows
            continue
        rows.extend(batch.slice(offset, size - len(rows)).to_pylist())
        offset = 0
        if len(rows) == size:
            return rows
    raise ValueError(f"Requested {size} rows from {filename}, found {len(rows)}")


def clean_dapo(row):
    prompt = row.get("prompt")
    reward = row.get("reward_model")
    if not prompt or not isinstance(prompt[0], dict) or not isinstance(reward, dict):
        return None
    question = str(prompt[0].get("content") or "").strip()
    if question.startswith("Solve the following math problem step by step."):
        question = question.partition("\n\n")[2]
    question = re.sub(r'\n\s*Remember to put your answer on its own line.*$', "", question).strip()
    answer = reward.get("ground_truth")
    if isinstance(answer, list):
        answer = answer[0] if answer else None
    if answer is None or not question or not str(answer).strip():
        return None
    return {"question": question, "answer": f"#### {answer}"}


def read_dapo_train(size, offset):
    rows, seen = [], set()
    if not size:
        return rows
    for batch in parquet_batches(DAPO, DAPO_REVISION, "data/dapo-math-17k.parquet", ["prompt", "reward_model"]):
        for row in batch.to_pylist():
            example = clean_dapo(row)
            if not example:
                continue
            key = " ".join(example["question"].split())
            if key in seen:
                continue
            seen.add(key)
            if len(seen) <= offset:
                continue
            rows.append(example)
            if len(rows) == size:
                return rows
    raise ValueError(f"Requested {size} distinct DAPO questions, found {len(rows)}")


def load_math_data(name, train_size, eval_size, train_offset, eval_offset):
    if name == "gsm8k":
        train = read_rows(grpo.DATASET, grpo.DATASET_REVISION, "main/train-00000-of-00001.parquet",
                          ["question", "answer"], train_size, train_offset)
        evaluation = read_rows(grpo.DATASET, grpo.DATASET_REVISION, "main/test-00000-of-00001.parquet",
                               ["question", "answer"], eval_size, eval_offset)
        metadata = {"dataset": grpo.DATASET, "dataset_revision": grpo.DATASET_REVISION,
                    "eval_dataset": grpo.DATASET, "eval_dataset_revision": grpo.DATASET_REVISION}
    else:
        train = read_dapo_train(train_size, train_offset)
        aime = read_rows(AIME, AIME_REVISION, "data/train-00000-of-00001-243207c6c994e1bd.parquet",
                         ["problem", "answer"], eval_size, eval_offset)
        evaluation = [{"question": row["problem"], "answer": f"#### {row['answer']}"} for row in aime]
        metadata = {"dataset": DAPO, "dataset_revision": DAPO_REVISION,
                    "eval_dataset": AIME, "eval_dataset_revision": AIME_REVISION}
    return train, evaluation, metadata
