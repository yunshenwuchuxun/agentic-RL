# 提前执行的九项实验

共同基座是 Qwen3.5-4B。实验使用 Modal 单卡和小规模数据，指标与样例保存在本机，训练权重保存在 Modal Volume `agentic-rl-grpo`。

| 实验 | 更新 | 固定评测 前 → 后 | 本机产物 |
|---|---:|---|---|
| OPSD | 2 | AIME25 0/3 → 0/3 | [指标](opsd/20261126-142440-1aa73f/metrics.json) · [样例](opsd/20261126-142440-1aa73f/examples.jsonl) |
| General OPD | 教师 3，学生 2 | DeepMath 0/3 → 0/3 | [指标](general-opd/20261126-142714-9d9074/metrics.json) · [样例](general-opd/20261126-142714-9d9074/examples.jsonl) |
| Medical OPD | 教师 4，学生 2 | MedQA-zh、C-Eval logic 各 0/3 → 0/3 | [指标](medical-opd/20261126-142954-a1fe01/metrics.json) · [样例](medical-opd/20261126-142954-a1fe01/examples.jsonl) |
| Vision GRPO | 5 | GeoQA 1/3 → 1/3 | [指标](vision-grpo/20261126-150531-a85589/metrics.json) · [样例](vision-grpo/20261126-150531-a85589/examples.jsonl) |
| ALFWorld | 4 | 完成 0/2 → 0/2，平均轨迹奖励 0.27 → 0.27 | [指标](alfworld/20261126-144747-195d80/metrics.json) · [样例](alfworld/20261126-144747-195d80/examples.jsonl) |
| TEMPO | actor 3，critic 3 | 完成 0/2 → 1/2，平均轨迹奖励 0.27 → 0.71 | [指标](tempo/20261126-145115-a9c80d/metrics.json) · [样例](tempo/20261126-145115-a9c80d/examples.jsonl) |
| AgentOPSD | 4 | 完成 0/2 → 0/2，平均轨迹奖励 0.27 → 0.29 | [指标](agentopsd/20261126-143327-862869/metrics.json) · [样例](agentopsd/20261126-143327-862869/examples.jsonl) |
| Spec-o3 | SFT 3，GRPO 1 | SFT 适配器 0/2 → GRPO 适配器 0/2 | [指标](spec-o3/20261126-145326-6223f8/metrics.json) · [样例](spec-o3/20261126-145326-6223f8/examples.jsonl) |
| Tournament-GRPO | 2 | 回答正确 0/2 → 0/2 | [指标](tournament-grpo/20261126-143902-343f35/metrics.json) · [样例](tournament-grpo/20261126-143902-343f35/examples.jsonl) |

三项蒸馏都记录了学生自己生成的 token，以及教师和学生在这些相同 token 上的 logprob。OPSD 的教师看到参考解。为复用 4B 基座，General OPD 使用 DeepMath 训练自己的教师 LoRA，Medical OPD 使用医疗 SFT 训练教师 LoRA。两份教师与学生权重在各自的 Modal 运行目录。每组评测的生成上限为 128 tokens，OPSD 和 General OPD 的保留评测样例在上限内未输出可评分的最终答案。

AgentOPSD 在真实 TextWorld 游戏里根据技能提示产生逐轮教师证据，日志保留了轮次差异。Tournament-GRPO 用固定 HotpotQA 语料和冻结的 4B 基座裁判，12 场成对比较的胜者和分差均已保存。

三项 TextWorld 实验让模型从环境给出的动作候选中选一项，短轨迹用状态变化和拾取事件提供训练信号，同时记录实际胜局。TEMPO 的日志保留了正确终止标记、每个短分支的终点估值和通往 actor 的回报，另有独立的 critic 适配器。

Spec-o3 从官方冷启动数据取原始光谱图及标签做监督更新，再用 SpecVI 的真实波长、通量与红移重绘窗口。保留的训练样例包含 4500–6800 Å 的成功重绘和超出范围的失败调用。第一轮在小显存卡上超过显存，重跑启用梯度检查点并调低图片尺寸，峰值显存 10.50 GiB。

Vision GRPO 的首轮自由生成在 96 tokens 内没输出可评分的选项，四组均没有更新。重跑预置 `\boxed{`，由模型生成选项和结束括号。6 组采样中有 5 组完成实际更新，图片网格及原始回答已经保留。[自由生成记录](vision-grpo/20261126-144250-85d932/metrics.json)

11 月 26 日 23:11 完成第 15 项小规模实验。切换至这九项前后，工作区账单抵扣从 $4.69 到 $6.07，阶段差额约 $1.38，实付 $0。剩余 $23.93 继续用于已启动的独立补评。[补评进度](heldout/summary.md)

[11 月前六项结果](november_summary.md) · [运行与账单记录](remaining_queue.jsonl) · [Modal 账单](https://modal.com/settings/yunshenwuchuxun/usage?tab=budgets)
