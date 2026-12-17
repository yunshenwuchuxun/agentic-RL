# Agentic RL 实验笔记

[系列导读 · 从一道数学题到会用工具的智能体](https://uestc.de5.net/blog/agentic-rl)

这 15 个实验都用 Qwen3.5-4B 在 Modal 上运行。每篇博客从论文或技术资料讲起，再对照代码和实验结果。点击实验名可以查看对应的运行记录。

| 篇次 | 实验记录 | 博客 |
| --- | --- | --- |
| 01 | [GRPO](runs/grpo/) | [四份答案，两对两错，模型该向谁学？](https://uestc.de5.net/blog/agentic-rl-grpo) |
| 02 | [GSPO](runs/gspo/) | [整段回答的概率变了多少？](https://uestc.de5.net/blog/agentic-rl-gspo) |
| 03 | [DAPO](runs/dapo/) | [全组都答错，还值得再采一轮吗？](https://uestc.de5.net/blog/agentic-rl-dapo) |
| 04 | [Search-R1](runs/search-r1/) | [搜来的那段话，也要让模型学着写吗？](https://uestc.de5.net/blog/agentic-rl-search-r1) |
| 05 | [ReTool](runs/retool/) | [Python 已经算对了，模型为什么还会答错？](https://uestc.de5.net/blog/agentic-rl-retool) |
| 06 | [PyTrio-Jev](runs/pytrio-jev/) | [五个字段都答对，有多难？](https://uestc.de5.net/blog/agentic-rl-pytrio-jev) |
| 07 | [Tournament-GRPO](runs/tournament-grpo/) | [四份报告怎么决出胜负？](https://uestc.de5.net/blog/agentic-rl-tournament-grpo) |
| 08 | [General OPD](runs/general-opd/) | [为什么让学生先写，老师再批？](https://uestc.de5.net/blog/agentic-rl-general-opd) |
| 09 | [OPSD](runs/opsd/) | [同一个模型，怎么教会自己？](https://uestc.de5.net/blog/agentic-rl-opsd) |
| 10 | [Medical OPD](runs/medical-opd/) | [两道题都得零分，该改哪一步？](https://uestc.de5.net/blog/agentic-rl-medical-opd) |
| 11 | [ALFWorld](runs/alfworld/) | [找的是闹钟，拿走光盘为什么也得分？](https://uestc.de5.net/blog/agentic-rl-alfworld) |
| 12 | [TEMPO](runs/tempo/) | [游戏只走了两步，剩下六步怎么算？](https://uestc.de5.net/blog/agentic-rl-tempo) |
| 13 | [AgentOPSD](runs/agentopsd/) | [教师不赞成拿光盘，为什么学生还在学？](https://uestc.de5.net/blog/agentic-rl-agentopsd) |
| 14 | [Vision GRPO](runs/vision-grpo/) | [给答案写了半个方框，模型终于开始更新了](https://uestc.de5.net/blog/agentic-rl-vision-grpo) |
| 15 | [Spec-o3](runs/spec-o3/) | [选对了波长，就能认出这颗星吗？](https://uestc.de5.net/blog/agentic-rl-spec-o3) |

## 在 Modal 上复现 GSM8K GRPO

这是 Datawhale `agentic-rl-lab` 的同步 GRPO 入门实验。模型是 Qwen3.5-4B，数据是 GSM8K，更新的是 LoRA rank 32 适配器。原版的训练调用由 Modal 单卡上的 Transformers、PEFT 和 PyTorch 实现。[上游实验脚本](https://github.com/datawhalechina/agentic-rl-lab/blob/8630864d9f007cb871b096b23d7a2242b2260be4/experiments/grpo/01-demo-sync.py) · [上游实验手册](https://datawhalechina.github.io/agentic-rl-lab/experiments/grpo/)

### 运行

安装并登录 Modal CLI 后，在项目目录运行下面的命令。默认取 GSM8K 训练集的前 12 道题，分 3 步，每题采样 4 条回答，生成上限为 256 tokens。另取测试集前 8 道题做固定设置的前后评测。

```bash
modal run modal_train.py
```

要用上游手册里 10 步示例的采样规模，运行以下命令。命令结束时会打印本地 `metrics.json` 路径以及从 Modal Volume 下载 LoRA 的命令。首次运行会下载模型，缓存会在后续运行中复用。[Modal CLI 文档](https://modal.com/docs/reference/cli/run)

```bash
modal run modal_train.py --steps 10 --batch-size 4 --group-size 8 --max-tokens 512
```

### 读代码

1. 从 `modal_train.py` 的 `main()` 看参数和远程调用，再读 `run()` 中的模型、数据和优化器初始化。
2. 打开 `grpo.py` 的 `sample_group()`，看如何用当前模型为同一道题生成一组回答并保留采样 logprob。最后一个 `\boxed{...}` 决定 0/1 reward。
3. 在 `train_step()` 里跟一遍组内 `reward - mean(reward)`、退化组跳过和重要性采样 loss。`completion_logprobs()` 取新策略在回答 token 上的 logprob，采样时的旧 logprob 来自 rollout。
4. 看 `metrics.json` 里 `train_tokens`、`optimizer_step` 和同一题的正负 advantage 示例。在固定的测试子集上，`eval_before` 和 `eval_after` 给出训练前后的答对题数。

采样使用全分布（temperature 1.0、top-p 1.0、关闭 top-k）。GRPO 的 `importance_sampling` loss 按有效回答 token 数归一化。每批统一采样后做一次更新，然后保存 JSON 指标和固定题集的评测结果。模型和数据集 revision 固定在 `grpo.py` 和 `math_data.py`。[PyTRIO 的 importance sampling 定义](https://docs.pytrio.com/guide/loss_fn#importance_sampling)

按 Modal 公开费率，一张 L4 加 2 个 CPU 核和 24 GiB 内存约 **$1.09/小时**。容量不足时会依次尝试 A10、L40S 和 A100 40 GB，实际卡型和用时记录在指标里。训练函数限制在 20 分钟内，Starter 的 $30/月额度适用于这里用的 Modal Functions 算力。[Modal 价格](https://modal.com/pricing)

## 11 月对照实验

同题对照固定模型、随机种子、候选训练题和评测题，分别训练三个 LoRA。每轮记录题目哈希和有效更新次数。`compare` 给 DAPO 同样的候选题预算，验证动态补采时可单独提高 `--candidate-multiplier`。

```bash
modal run modal_train.py --algorithm compare --steps 2 --batch-size 4 --group-size 4 --max-tokens 256 --eval-size 4
modal run modal_train.py --algorithm dapo --steps 2 --batch-size 2 --candidate-multiplier 3 --max-tokens 256 --eval-size 4
```

另外三项走 `modal_tasks.py`。Search-R1 在 HotpotQA 自带的 Wikipedia 段落中检索，ReTool 在 GSM8K 上执行限定的 Python 算术，PyTrio-Jev 在 Typed Decisions 上监督各字段的候选符号。工具版评测还会记录同一评测题关掉工具时的结果。

```bash
modal run modal_tasks.py --task search-r1
modal run modal_tasks.py --task retool
modal run modal_tasks.py --task pytrio-jev --steps 2 --batch-size 2 --eval-size 4
```

本机产物位于 `runs/<算法>/<run_id>/`。需要看训练逻辑时，先打开 `grpo.py` 的 `train_step()`，再看 `agent_tasks.py` 的 `rollout()` 和 `jev.py` 的 `encode_record()`。

`modal_eval.py` 在云端加载已有 adapter，并在同一批新测试题上比较基座和当前 adapter。对工具任务，它同时记录关闭工具的对照。评测结果和代表样例落到本机的 `runs/heldout/`。11 月批量评测由 `november_sweep.py` 按实际账单逐批分配。每批进度写入 `runs/november_sweep.jsonl`，结果汇总写入 `runs/heldout/summary.md`。

## 其余九章

| 实验 | 运行入口 | 读代码时可跟踪的训练信号 |
|---|---|---|
| OPSD、General OPD、Medical OPD | `modal_remaining.py::distill` | 在 `distillation.py` 里找到 student 自采样回答，沿同一串 token 对照 teacher 和 student 的 logprob。OPSD 给冻结教师参考解，General OPD 和 Medical OPD 先各训练一份 4B 教师 LoRA。 |
| Vision GRPO、Spec-o3 | `modal_labs.py::visual` | 在 `visual_policy.py` 看图片输入与文本 token 对齐。Spec-o3 从冷启动适配器继续，对真实光谱的指定波长区间绘图，工具返回带着新图进入下一轮。 |
| ALFWorld、TEMPO、AgentOPSD | `modal_labs.py::environment` | 在 `alf_labs.py` 看实际 TextWorld 状态转移、短分支的 critic bootstrap、带技能提示的教师逐轮 logprob。 |
| Tournament-GRPO | `modal_labs.py::tournament` | 在 `tournament_lab.py` 看基座模型如何对检索报告换序打分，两轮淘汰赛的胜场如何进入组内 advantage。 |

`remaining_queue.py` 逐批读取 11 月工作区账单并用共用锁控制 GPU 队列。每章指标和样例在本机 `runs/<实验>/<run_id>/`，教师、critic 和最终权重在同路径的 Modal Volume 中。
