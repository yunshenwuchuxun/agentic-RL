# Agentic RL 实验资源与存储规划

目标是在 **2026 年 11 月和 12 月内跑完 Datawhale 的全部 15 个实验**，总上限 $60，每月各 $30。按学习用的小规模配置验收，每个实验留下代码、配置、指标和轨迹。上游版本以 `8630864` 为参考。环境配置和 Loss Functions 两章直接阅读与本机验证，云端预算为 $0。[上游实验目录](https://github.com/datawhalechina/agentic-rl-lab/tree/8630864d9f007cb871b096b23d7a2242b2260be4/experiments)

## 模型怎么分配

上游 15 个实验都给出了 **Qwen3.5-4B** 的运行路径。作者报告的训练涉及 **两个基座**，即贯穿各章的 4B 和 Spec-o3 扩展对照的 **Qwen3.5-9B**。General OPD 另默认用 **Qwen3.8-27B** 给 student 的 token 打分，Spec-o3 的评测脚本也列了 27B 的用法。Tournament-GRPO 的上游流程还可用外部 Jev 和 DeepSeek 裁判。[General OPD](https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/) · [Spec-o3](https://datawhalechina.github.io/agentic-rl-lab/experiments/spec-o3/) · [Spec-o3 评测源码](https://github.com/datawhalechina/agentic-rl-lab/blob/8630864d9f007cb871b096b23d7a2242b2260be4/experiments/spec-o3/eval.py#L17) · [Tournament-GRPO 配置](https://github.com/datawhalechina/agentic-rl-lab/blob/8630864d9f007cb871b096b23d7a2242b2260be4/experiments/tournament-grpo/start.md)

学习主线固定 **一个 Qwen3.5-4B 基座**，在 Modal Volume 复用模型、tokenizer 和数据。每个算法用各自的 LoRA。General OPD 的小规模学习版可用同一 4B 基座上单独训练的数学 SFT adapter 作 teacher，按阶段生成、打分、更新。原版 27B teacher 和 9B 扩展留到需要专门比较时估算成本。

## 每月算力预算

Modal Starter 每月包含 $30 Functions/Sandboxes 算力。两个月分别遵守各自的 $30 上限。额度按工作区共享，启动前核对该账期余量。在 Modal Functions 上运行开权重模型，搜索用免费后端或固定结果，裁判用开权重模型，以便所有必跑实验都从这笔额度支出。[Modal 价格与套餐](https://modal.com/pricing)

| 账期 | 实验 | 首轮预留 | 重跑与扩大评测 | 月末补跑或调试 | 上限 |
|---|---|---:|---:|---:|---:|
| **11 月，6 项** | GRPO、GSPO、DAPO、Search-R1、ReTool、PyTrio-Jev | $7.50 | $19.50 | $3.00 | **$30.00** |
| **12 月，9 项** | Vision GRPO、ALFWorld、OPSD、General OPD、Medical OPD、TEMPO、AgentOPSD、Spec-o3、Tournament-GRPO | $16.50 | $7.50 | $6.00 | **$30.00** |

截至 11 月 26 日 21:20，六项首轮和扩大版均已完成。本机保留了[六项结果](runs/november_summary.md)和[扩大版数学同题对照](runs/compare/20261126-122214-e3f247/summary.md)，权重在 Modal Volume。工作区 11 月账单已抵扣 **$3.13**，实付 **$0**。后续独立评测已启动，按账单逐批分配。[评测汇总](runs/heldout/summary.md)

11 月 26 日晚按新安排提前启动原定 12 月的九项。切换前工作区已抵扣 **$4.69**，余额 **$25.31**。先用该余额做九项小规模训练和固定评测，单卡串行。补评在新增实验验收后继续，只用当前账期可用额度，整个工作区实付上限为 **$0**。各批账单快照写入 `runs/remaining_queue.jsonl`。[Modal 账单](https://modal.com/settings/yunshenwuchuxun/usage?tab=budgets)

11 月 26 日 23:11，15 项学习规模训练和固定评测均已完成。九项提前执行的结果已验收，11 月独立补评已恢复。[九项结果](runs/remaining_summary.md) · [独立评测进度](runs/heldout/summary.md)

对每章用可复现的小样本跑通训练和固定评测，验证一次有效参数更新和本章特有的机制，将指标和代表性样例留本机，把权重留在 Modal。12 月启动前核对新账期额度。[Modal 账期说明](https://modal.com/docs/guide/billing)

## 11 月额度分配

| 实验或用途 | 用量预算 | 主要产出 |
|---|---:|---|
| GRPO | $3.00 | 固定评测题、记录答对率和截断率，建立三种数学 RL 方法共用的基线。含已用额度。 |
| GSPO | $4.00 | 同模型同题对照 token-level 与 sequence-level 更新，记录序列裁剪比例和评测结果。含已用额度。 |
| DAPO | $5.00 | 对照固定采样和动态补采，记录有效组比例、单位更新耗时以及长度惩罚。 |
| Search-R1 | $6.00 | 在固定检索环境上比较有搜索与关搜索的结果，保留多轮检索轨迹。 |
| ReTool | $6.00 | 在同一评测集对照有无 Python 工具，记录工具执行成功率、答对率和轨迹。 |
| PyTrio-Jev | $3.00 | 完成决策标签监督微调，比较微调前后的固定集准确率，有余量再评估校准。 |
| 11 月 30 日补跑 | $3.00 | 优先补验收缺失项，其次扩展固定评测或补一个 seed。 |
| **11 月合计** | **$30.00** | 包含当月已入账用量。 |

每批完成后用 Modal 账单更新余量。月底把补跑拆成短作业，按已入账余额调整题量，尽量用足 $30 额度并把实付控制在 $0。如果某个工具实验的实现延误，先把当月可用额度用于已就绪实验的固定评测或多 seed 对照，并把待完成的实验纳入 12 月的执行窗口。[Modal 定价](https://modal.com/pricing) · [Modal 实付上限](https://modal.com/docs/guide/budgets#spend-limits)

## 执行排期

| 时间 | 验收的实验 | 要看到的结果 |
|---|---|---|
| 11 月 27–28 日 | GRPO、GSPO、DAPO | GRPO 首轮已完成。固定小样本做三种算法的对照，核对 GSPO 的序列 ratio 和 DAPO 的动态补采、长度惩罚。 |
| 11 月 29 日 | Search-R1、ReTool | 保存带搜索或 Python 执行结果的多轮轨迹，核对环境返回怎样进入上下文，以及哪些模型 token 参与 loss。 |
| 11 月 30 日 | PyTrio-Jev、额度内补跑 | 验证结构化决策标签的监督位置和固定评测，按 11 月账单余额补齐对照。 |
| 12 月 1–6 日 | Vision GRPO、ALFWorld | 分别完成有图片输入的数学 rollout 和有环境状态转移的文字游戏 rollout。 |
| 12 月 7–13 日 | OPSD、General OPD、Medical OPD | 保存 teacher 对 student 回答的 token 打分。医疗版贯通小样本 SFT、蒸馏与固定题评测。 |
| 12 月 14–20 日 | TEMPO、AgentOPSD | 验证 macro-step 和生成式 critic，以及带 Skill 的教师如何分配 turn-level credit。 |
| 12 月 21–27 日 | Spec-o3、Tournament-GRPO | 贯通光谱 SFT → GRPO，以及报告成对比较到淘汰赛奖励。 |
| 12 月 28–31 日 | 全部 15 项验收 | 用剩余额度修复重跑，核对固定评测、代表样例、云端权重路径和实际账单。 |

日期为计划窗口。先按实验小样本规模验证独有机制，每次用量接近本月分配时，优先减小组数、图像尺寸或多轮长度，保留该章必须验证的训练信号。11 月有实验延误时，优先用 12 月的重跑预留补齐，统一在 12 月底按 15 项逐一验收。

写笔记时，先用固定输入比较同一步的训练信号。GRPO 到 GSPO 重点看 ratio 从 token 到 sequence 的变化，DAPO 重点看动态补采改变了哪些组。Search-R1、ReTool、ALFWorld 重点看工具返回如何进下一轮上下文和哪些 token 参与 loss。OPSD 和 AgentOPSD 再看 teacher 的打分位置及信用分配。

以当前用的 2 个 CPU 核、24 GiB 主存作为估算基准：L4 约 $1.09/小时，A10 约 $1.39/小时，L40S 约 $2.24/小时，A100 40 GB 约 $2.38/小时。单作业先设 20 分钟，测到实际每步耗时、显存峰值和生成长度之后再放大。按这个配置，20 分钟约 $0.36–$0.80；实际用量以账单为准。[Modal 费率](https://modal.com/pricing)

| 实验分组 | 实验 | 第一轮跑法与资源 | 单项预留 |
|---|---|---|---:|
| 1 | GRPO | GSM8K，Qwen3.5-4B LoRA，先验证 3 步，再用实测吞吐规划上游 10 步配置。L4 或 A10。 | $1.00 |
| 1 | GSPO | 复用数学 rollout 和奖励，切换到 sequence-level ratio。DAPO-Math 固定小样本，L4 或 A10。 | $1.00 |
| 1 | DAPO | 复用 DAPO-Math 和评测样本，限制首轮动态补采次数，记录有效组比例和补采开销。L4 或 A10。 | $1.50 |
| 1 | PyTrio-Jev | 截取 Typed Decisions 和 ToolACE 的小样本，验证决策标签、训练及固定集评测。L4 或 A10。 | $1.00 |
| 1 | Vision GRPO | GeoQA 先用几十张图，控制图片分辨率和生成长度。4B 单卡，按显存升到 L40S。 | $1.50 |
| 2 | General OPD | DeepMath 先固定一小批题，独立的 4B 数学 SFT teacher 与 student 分阶段运行，在云端保存目标 token 的 teacher logprob。上游 27B 参考实验单独估价。 | $1.50 |
| 2 | OPSD | 复用 4B 基座，固定 step-0 teacher，在自采样回答上验证双 prompt 和蒸馏 loss。L4 或 A10。 | $1.50 |
| 2 | Medical OPD | 先缩小 Medical SFT、蒸馏和 MedQA-zh / C-Eval 评测，各阶段复用同一 4B 基座。 | $3.00 |
| 3 | Search-R1 | NQ / HotpotQA 小样本，先用 Wikipedia 后端，缓存搜索返回，限制每条轨迹的搜索轮数。L4 或 A10。 | $1.50 |
| 3 | ReTool | DAPO-Math 小样本，工具隔离执行在云端，限制 Python 工具调用次数和单次执行时间。L4 或 A10。 | $1.50 |
| 3 | Tournament-GRPO | 先用少量研究题、固定检索结果和开权重裁判验证淘汰赛流程。上游 DeepSeek Search、Jina Reader、Jev 与评测裁判另列预算。 | $2.00 |
| 4 | ALFWorld | 云端 Linux CPU 跑 text-only TextWorld；4B 单卡生成。先跑少量游戏，控制最大动作数和轨迹长度。 | $1.50 |
| 4 | TEMPO | 复用 ALFWorld 数据和环境镜像；actor 和 critic 共用同一模型。小规模验证 critic warm-up、macro-step 和恢复。 | $1.50 |
| 4 | AgentOPSD | 复用 ALFWorld 环境，先用少量游戏验证带 Skill 的 self-teacher 与 turn-level credit，按显存选卡。 | $2.00 |
| 5 | Spec-o3 | 云端取少量光谱、图片和标注做 4B SFT → GRPO → 评测。完整数据和 9B 放大实验单独估价。 | $2.00 |
| | **计划合计** | 按上述 11 月和 12 月的安排分配。 | **$24.00** |

按顺序一次跑一个 GPU 作业。各实验先固定 seed、训练子集和评测集，验证至少一次有效参数更新，并保存小规模固定集的前后评测。后续根据真实的训练与评测用量估算完整配置。长轨迹优先记录每题生成长度、工具轮数、平均步时和显存，蒸馏额外记录 teacher 打分开销。[ALFWorld 的长轨迹成本](https://datawhalechina.github.io/agentic-rl-lab/experiments/alfworld/) · [General OPD 模型配置](https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/) · [Spec-o3 实验记录](https://datawhalechina.github.io/agentic-rl-lab/experiments/spec-o3/) · [Tournament-GRPO 快速启动](https://datawhalechina.github.io/agentic-rl-lab/experiments/tournament-grpo/start.html)

首轮 GRPO 在 A10G 上的第 1 步用时 **88.6 秒**，有 **987 个有效训练 token**。8 题的训练前评测约用 3 分钟。把训练和评测都放进一个调用时，需要给两者分别估时。更长实验如需拆成多个调用，先补优化器状态、随机数状态和数据游标的续训检查点。

2026-11-26，按用户确认，Modal 工作区的 **spend limit**（抵扣后实付上限）已设为 **$0**，并在控制台核实生效。执行时按工作区共享额度检查余额，月末按入账用量逐批收尾。[Modal 工作区用量](https://modal.com/settings/yunshenwuchuxun/usage?tab=budgets) · [Modal 预算文档](https://modal.com/docs/guide/budgets)

## 本机和云端怎么放

2026-11-26 最新检查到本机约 **42 GiB 可用**，数据卷已用约 **90%**。给项目的本机文件预留 **500 MiB**，本机可用空间以 **10 GiB** 为下限。全局 Hugging Face 与 uv 缓存是其他项目可能共用的空间，预算按现有占用计算。

| 内容 | 放在哪里 | 保留方式 |
|---|---|---|
| 源码、README、学习笔记 | 项目根目录和 `notes/` | 轻量文本，可随代码长期保留。 |
| 运行配置、汇总指标、少量样例 | 本机 `runs/`，以后按 `runs/<实验>/<run_id>/` 归档 | 每轮保留 `metrics.json`、运行命令、配置和少量轨迹。首轮 GRPO 已使用 `runs/<run_id>/metrics.json`。 |
| 基座、tokenizer、teacher 模型 | 现有 Modal Volume 的 `/experiment/huggingface/` | 同一模型及 revision 跨实验共用。给首轮模型缓存预留 20–40 GiB。 |
| 完整数据集、图片、光谱、环境文件 | Modal Volume 的 `/experiment/datasets/<数据集>/<revision>/` | 原始数据和派生小样本带版本；跨实验复用。初始预留 20–40 GiB。 |
| LoRA、恢复训练状态、完整轨迹 | Modal Volume 的 `/experiment/runs/<实验>/<run_id>/` | 每个实验优先保存最终 adapter，长任务另保留一份最近可续训状态，完整轨迹压缩存云端。初始预留 10–20 GiB。 |

现有 Modal Volume 名为 `agentic-rl-grpo`。首轮云端空间按 **50–100 GiB** 规划，Modal Volume 套餐含最多 1 TiB 免费存储用量，按整个工作区一起计算。4B 基座单份 BF16 权重已在数 GiB 量级；完整权重和数据集中放云端。首轮 LoRA 有约 6,493 万个可训练参数，按 FP32 约 248 MiB。如需在本机读权重，按需取一个 adapter；多份权重或完整数据归档到后续可用的外置 SSD。[Modal Volumes](https://modal.com/docs/guide/volumes) · [Modal 存储计费](https://modal.com/pricing)

每份运行记录应能回溯模型与数据 revision、seed、训练和评测参数、有效更新次数、GPU 型号、时长，以及云端产物路径。本机优先下载这些记录，便于对着代码复盘。
