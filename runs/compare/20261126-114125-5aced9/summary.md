# GRPO、GSPO、DAPO 同题对照

Qwen3.5-4B，GSM8K，seed 42。每个算法使用完全相同的 8 道训练题和 4 道测试题，已校验题目哈希。每道题采样 4 次，最多 256 个生成 token。

| 算法 | 实际更新 | 有效训练 token | 训练前 | 训练后 | 每步裁剪比例 | 指标 | 样例 |
|---|---:|---:|---:|---:|---|---|---|
| GRPO | 2 | 3671 | 3/4 | 3/4 | 0%、0% | [JSON](../../grpo/20261126-114125-5aced9/metrics.json) | [JSONL](../../grpo/20261126-114125-5aced9/examples.jsonl) |
| GSPO | 2 | 2929 | 3/4 | 3/4 | 25%、0% | [JSON](../../gspo/20261126-114125-5aced9/metrics.json) | [JSONL](../../gspo/20261126-114125-5aced9/examples.jsonl) |
| DAPO | 2 | 2983 | 3/4 | 3/4 | 0%、0% | [JSON](../../dapo/20261126-114125-5aced9/metrics.json) | [JSONL](../../dapo/20261126-114125-5aced9/examples.jsonl) |

本次用于对照代码和训练信号。固定了三者的候选题数量；DAPO 的动态补采在单独的运行中检验。每个方法的 adapter 存于 Modal Volume `agentic-rl-grpo` 的同名运行目录。

## DAPO 单独补采

每步目标是 2 个有效组，候选上限为 6 组。第一步采了 6 组，保留 2 组；第二步采了 6 组，保留 1 组。两个 step 都完成了参数更新，同时产生了长度惩罚。固定 4 题评测为 3/4 → 2/4。[完整指标](../../dapo/20261126-115401-e3b186/metrics.json) · [样例](../../dapo/20261126-115401-e3b186/examples.jsonl)
