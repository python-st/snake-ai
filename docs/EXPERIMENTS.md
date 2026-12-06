# 实验记录 / Experiment log

English summary at the end. 以下是全部实测数据，命令都可复现。

## 0. 结论先行

1. **奖励稀疏不是瓶颈**：把稀疏奖励换成稠密奖励、再加"空间塑形"、再加 n 步回报，评估分数都没有本质提升。
2. **瓶颈是观测**：60 局贪婪对局里，58 局死亡时已经**没有任何安全动作**——陷阱是十几步前布下的；而那 100% 的死亡步，观测里早就把致命方向标成危险了。它看得见眼前，看不见十几步后的自己。
3. **环境上限不低**：同一套奖励下，一个不学习的最短路启发式（`baseline_bfs.py`）平均 **72.3** 个果子，我们 25~31。差距在策略学习，不在环境或奖励。
4. **加宽观测只值 +6**，不足以突破；想再往上要更长训练、更大结构或带前瞻的策略。

## 1. 环境上限 vs 学习策略（BFS 基线）

| 对象 | 平均 | 最高 | 死因 |
| --- | --- | --- | --- |
| BFS 基线（不学习，20 局） | **72.3** | 102 | 全是撞自己 |
| DQN 14 维（60 局贪婪） | 25.1 | 45 | 60/60 撞自己 |

## 2. 奖励稀疏性对照

| 实验 | 预算 | 训练期评估最佳 | 60 局均值 |
| --- | --- | --- | --- |
| 旧稀疏奖励 +1 / −1 | 400k | 29.80 | 25.1 |
| 新稠密奖励 +5 / −3 / +0.5 / −0.1 / +8 | 300k | 28.30 | 25.1 |
| 再加"空间塑形" k=0.02 | 200k | 23.45 | 21.7 |
| 再加"空间塑形" k=0.08 | 200k | 24.20 | 23.4 |
| 同预算对照（无空间塑形） | 200k | 26.90 | 23.2 |

**稀疏 → 稠密：0 收益；再加空间项：反而更差。**

## 3. 观测宽度

| 观测 | 预算 | 训练期评估最佳 | 60 局均值 |
| --- | --- | --- | --- |
| 14 维（原规格） | 400k | 28.30 | 25.1 |
| **39 维**（14 + 5×5 局部视野） | 400k | **33.05** | **31.3** |

## 4. n 步回报

| 设置 | 预算 | 60 局均值 |
| --- | --- | --- |
| n=1 | 300k | 25.1 |
| n=3 | 300k | 26.9 |
| n=5 | 300k | 27.6 |
| 39 维 + n=5 | 300k | 26.8 |

> ⚠️ n>1 这三行是在一个已修复的 bug 下跑的：当时自举折扣恒用 γ（正确应为 γ^k），目标被系统性高估。
> 修复后有回归断言（`sanity.py: test_nstep_bootstrap`），但这几行分数需要重测才算数。

## 5. 死法诊断（为什么它学不动）

| 指标 | 数值 |
| --- | --- |
| 死亡那一步仍有安全动作 | **2 / 60**（3%） |
| 可选安全动作数分布 | `[58, 1, 1, 0]`（0 个安全动作的局数 = 58） |
| 观测里已把致命方向标为危险、它照样撞 | **60 / 60**（100%） |

## 6. 毒果惩罚（"加大惩罚"为什么没用）

| 设置 | 吃毒果次数 / 60 局 | 平均分 |
| --- | --- | --- |
| 14 维，惩罚 −0.5 | 50 | 24.6 |
| 14 维，惩罚 **−3**（当前默认） | 69 | 24.7 |
| **18 维（14 + 4 维毒果方向）**，惩罚 −3 | **49** | 23.1 |

看不见的东西，罚多重都学不会 —— 要么把毒果放进观测（`--obs-poison`，18 维），要么用 CNN 的 4 通道网格。

## 7. 参考项目奖励机制的移植实验

参考 `snake-ai-master`（Apache-2.0）的三个设计：死亡惩罚随蛇长缩放、果子奖励随蛇长增长、距离塑形对称。
实现为 `--reward-scheme ref`（默认 `mine`）。

| 方案 | 平均 | 中位 | 最高 |
| --- | --- | --- | --- |
| mine（现有） | **25.6** | 24 | 56 |
| ref（借鉴） | 22.2 | 24 | 42 |

没收益。原因是量级不匹配（对方奖励 ±1 量级，我们到 +13），而且它解决的问题（小网络传不动远期回报）不是我们的瓶颈（观测）。

## 8. 速度基准（本机：8 核 CPU，无 NVIDIA GPU）

| 网络 / 后端 | 参数量 | 端到端 | 速度 |
| --- | --- | --- | --- |
| MLP 14-32-40-32-24-4 / NumPy | 4,004 | ~1 ms | ~700-1200 步/秒 |
| cnn3(16/64/32)+fc1024 / NumPy | 2,130,612 | 238 ms | 4.2 步/秒 |
| cnn3(16/64/32)+fc1024 / torch-CPU | 2,130,612 | 92 ms | 10.9 步/秒 |
| **cnn3(16/64/32)+fc256 / NumPy** | **553,908** | 189 ms | 5.3 步/秒 |
| **cnn3(16/64/32)+fc256 / torch-CPU** | **553,908** | 63 ms | **15.9 步/秒** |

torch 与 NumPy 后端**数值等价**：同权重下 Q 值最大差 4.4e-6、损失差 3.6e-7，权重文件跨后端互通（差 3e-8）。

---

## English summary

1. **Sparse reward is not the bottleneck.** Switching from sparse (+1/−1) to dense shaping (+5/−3/+0.5/−0.1/+8) changed nothing; adding a "free-space" shaping term made it worse; n-step returns gave no reliable gain.
2. **The bottleneck is observation.** In 60 greedy episodes, 58 ended at a state with **zero safe actions** — the trap was set ~15 steps earlier — while 100% of those fatal steps already had the fatal direction flagged as dangerous in the 14-dim observation.
3. **The environment is not the limit.** A non-learning BFS heuristic scores **72.3** fruits on the same rewards, vs 25–31 for the DQN.
4. **Widening the observation only buys ~+6** (28.30 → 33.05 best; 25.1 → 31.3 mean with a 39-dim 5×5 local view).
5. Cross-backend (NumPy ↔ PyTorch) weights are numerically interchangeable (Q diff 4.4e-6); torch-CPU is 3× faster end-to-end at fc=256 (15.9 vs 5.3 steps/s).
