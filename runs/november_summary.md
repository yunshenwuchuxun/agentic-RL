# 11 月六项实验结果

2026-11-26 · Modal 单卡 Qwen3.5-4B / LoRA 学习规模。

| 实验 | 权重更新 | 固定评测 前 → 后 | 关闭工具 | 指标 | 样例 | Modal 适配器 |
|---|---:|---|---|---|---|---|
| grpo | 2 | 3/4 → 3/4 | — | [JSON](grpo/20261126-114125-5aced9/metrics.json) | [JSONL](grpo/20261126-114125-5aced9/examples.jsonl) | `runs/grpo/20261126-114125-5aced9/adapter` |
| gspo | 2 | 3/4 → 3/4 | — | [JSON](gspo/20261126-114125-5aced9/metrics.json) | [JSONL](gspo/20261126-114125-5aced9/examples.jsonl) | `runs/gspo/20261126-114125-5aced9/adapter` |
| dapo | 2 | 3/4 → 2/4 | — | [JSON](dapo/20261126-115401-e3b186/metrics.json) | [JSONL](dapo/20261126-115401-e3b186/examples.jsonl) | `runs/dapo/20261126-115401-e3b186/adapter` |
| search-r1 | 2 | 1/2 → 1/2 | 0/2 | [JSON](search-r1/20261126-120144-9d3e7a/metrics.json) | [JSONL](search-r1/20261126-120144-9d3e7a/examples.jsonl) | `runs/search-r1/20261126-120144-9d3e7a/adapter` |
| retool | 2 | 2/3 → 2/3 | 0/3 | [JSON](retool/20261126-121344-f30ebf/metrics.json) | [JSONL](retool/20261126-121344-f30ebf/examples.jsonl) | `runs/retool/20261126-121344-f30ebf/adapter` |
| pytrio-jev | 8 | 47/80 → 52/80 | — | [JSON](pytrio-jev/20261126-121217-5820dc/metrics.json) | [JSONL](pytrio-jev/20261126-121217-5820dc/examples.jsonl) | `runs/pytrio-jev/20261126-121217-5820dc/adapter` |

[GRPO / GSPO / DAPO 同题对照](compare/20261126-114125-5aced9/summary.md)。适配器文件在 Modal Volume `agentic-rl-grpo`。

Search-R1 在 HotpotQA 的固定 Wikipedia 段落上执行检索。ReTool 使用 GSM8K 和受限的 Python 算术，首轮工具标签由提示预置。Jev 使用 Typed Decisions 标签，梯度检查点降低了显存。

## 扩大版复跑

- 数学对照使用相同的 16 道训练题、6 道测试题和 seed 43。GRPO、GSPO、DAPO 分别更新 2、2、3 步，固定测试均为 5/6 → 4/6。[扩大版同题对照](compare/20261126-122214-e3f247/summary.md)
- Search-R1 在 18 条训练轨迹中完成 31 次检索，更新 3 步。固定测试 1/4 → 2/4，关闭搜索时 0/4。[指标](search-r1/20261126-125430-6c7fd4/metrics.json) · [样例](search-r1/20261126-125430-6c7fd4/examples.jsonl)
- ReTool 在 24 条训练轨迹中成功执行 12 次 Python 算术，更新 3 步。固定测试 3/4 → 4/4，关闭 Python 时 0/4。[指标](retool/20261126-130218-a1a5a9/metrics.json) · [样例](retool/20261126-130218-a1a5a9/examples.jsonl)
- PyTrio-Jev 用 Typed Decisions 的 `all` 配置训练 24 步。40 条测试记录共 200 个决策字段，答对数为 101 → 103，正确选项的平均负对数似然 2.003 → 1.079。[指标](pytrio-jev/20261126-131614-6fcd99/metrics.json) · [样例](pytrio-jev/20261126-131614-6fcd99/examples.jsonl)

[数学三组的 8 道新题对照与花费](compare/20261126-122214-e3f247/summary.md#8-道新题独立补评) · [后续独立评测和工作区额度用量](heldout/summary.md)

[提前完成的其余九项实验](remaining_summary.md)

## 阅读入口

先读 [`grpo.policy_loss` 和 `grpo.train_step`](../grpo.py)，对照三种方法用同一组 rollout 算 ratio、裁剪和更新的代码。然后从 [`agent_tasks.rollout`](../agent_tasks.py) 跟一条 Search-R1 或 ReTool 轨迹，检查工具返回如何进入下一轮 prompt。Jev 从 [`jev.encode_record`](../jev.py) 看每个决策字段的标签位置。
