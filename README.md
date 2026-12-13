# Snake DQN — 16×16 from scratch · NumPy & PyTorch

Double DQN plays a 16×16 snake with a hand-written convolutional network. No gym, no stable-baselines, no framework magic — the environment, the backprop, the trainer and the three tkinter windows are all written from scratch. Two interchangeable backends (hand-written NumPy, or PyTorch/GPU) share the same checkpoint format.

EN | [中文](#中文)

## English

### Highlights

| | |
| --- | --- |
| **Environment** | 16×16, start length 5, food +1, poison −3 (dies below 3), fully deterministic and seedable (`env.py`) |
| **Networks** | 3-conv CNN `16→64→pool→32→2048→fc256→4` (553,908 params) and MLP `14-32-40-32-24-4` (4,004 params); optional **CNN encoder + GRU** (`--policy cnn_gru`, torch only, stateful) |
| **Algorithm** | Double DQN, replay 50k, batch 64, target sync every 500 grad steps, Huber loss, global-norm clip 10, ε 1.0→0.05, optional n-step |
| **Backends** | hand-written NumPy backprop **or** PyTorch (CPU/CUDA/DirectML) — same weights, verified numerically identical (Q diff 4.4e-6) |
| **UI** | live training window (resizable board), separate score-curve window, separate cause-of-death table, snapshot/resume |
| **Verification** | 56 assertions (`sanity.py`) + 14 end-to-end gates (`accept.py`), including "weights are backend-interchangeable", "resume keeps ε" and "resume never overwrites a better `best.npz`" |

### Results (measured on 8-core CPU, no GPU)

| Setup | Best greedy eval | 60-episode mean |
| --- | --- | --- |
| 14-dim observation, MLP | 28.30 | 25.1 |
| **39-dim** (14 + 5×5 local view) | **33.05** | **31.3** |
| CNN+GRU on the 4×16×16 grid, from scratch (150k steps) | 3.15 | 3.5 (40 eps) |
| CNN+GRU **kick-started by a BFS teacher**, then 150k DQN steps | **21.35** | **20.7** (40 eps) |
| BFS heuristic (no learning, reference) | — | **72.3** |

The DQN plateaus around 25–31 fruits because **95% of deaths are self-traps it cannot see** — the 14-dim observation encodes only 2 cells ahead. A non-learning BFS agent scores 72.3 on the same rewards, so the reward function is not the bottleneck. Learning directly from the grid is much harder: from scratch the CNN+GRU reaches only ~3.5 fruits in 150k steps. Pretraining it for 100 seconds on BFS actions (DAgger) and then running the same 150k-step DQN fine-tune lifts it to **20.7** — so the network is not the bottleneck, sample efficiency is. Full experiment log (15 sections): [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

### GUI launcher (all Chinese)

```bash
python 启动器.py
```

One window with every setting as a field (policy, steps, lr, ε decay, batch, channels, GRU width, rewards, reward scale, output dirs) and two training buttons: **开始训练（界面）** starts the Tk visualiser, **后台训练** runs headless at full speed with the log streaming into the pane. You can switch between them at any time — the launcher stops the current run and syncs the checkpoint (live.npz ↔ last.npz) so the other mode continues from the same weights. The launcher builds the exact command line and prints it as the first log line, so what the window does and what the CLI does can never diverge; the training log (all Chinese) streams live into the pane. `accept.py` feeds the launcher's command line back into `train.py --help` to prove every flag it emits exists.

### Quick start

```bash
git clone https://github.com/python-st/snake-ai.git
cd snake-ai
pip install numpy pillow            # required
pip install torch tensorboard       # optional: GPU/CPU training backend + curves

python sanity.py                    # 56 correctness assertions
python accept.py                    # 12 end-to-end gates

python train.py --policy cnn3 --steps 200000 --out runs/dqn   # train
python watch_train.py --fresh                                  # live training UI
python play.py --model runs/dqn/best.npz                       # watch / play yourself
python render.py --model runs/dqn/best.npz --out demo.gif      # export a GIF
```

### Network

```
input 4 × 16 × 16            channels: body / head / food / poison
  conv3×3 16ch  → ReLU
  conv3×3 64ch  → ReLU
  maxpool 2×2   → 8 × 8 × 64
  conv3×3 32ch  → ReLU        → 8 × 8 × 32 = 2048
  flatten 2048  → Linear 256 → ReLU → Linear 4      (Q values, no softmax)
```

`--policy mlp` keeps the 14-dim vector network; `--policy cnn3 --backend torch --device cuda` runs the same CNN on a GPU.
Measured end-to-end speed: NumPy 5.3 steps/s, torch-CPU 15.9 steps/s, MLP ~700–1200 steps/s.

#### CNN encoder + GRU (`--policy cnn_gru`)

```
4×16×16 → conv16 → conv64 → maxpool → conv32 → flatten 2048 → Linear 256 → ReLU
        → GRU(256) → Linear 4
```

The GRU makes the policy **stateful**: Q(s_t) depends on the whole in-episode history, not just the current frame. That has three consequences the code has to honour, and each is pinned by an assertion in `sanity.py`:

1. **Hidden state is part of the transition.** The replay buffer stores `(h_t, h_{t+1})` next to `(s_t, a_t, r_t, s_{t+1})`. Without it, the target net would value a remembered state as if it were a fresh episode — a silent, wrong TD target that never shows up in the loss.
2. **Hidden state advances even when exploring.** `act()` always runs the forward pass; an ε-random action still has to move the memory forward, or every later `h` in that episode is off by one.
3. **It resets at every episode boundary.** Otherwise the previous game leaks into the next one.

Known trade-off: this is R2D2's *stored-state* approach — replayed samples carry the hidden state from when they were collected, which goes stale as the policy diverges. Burn-in would help; it is not implemented here because it costs another forward pass over a sequence per batch, and this box is CPU-only.

Measured end-to-end on CPU: **12 steps/s** (GRU 256, batch 64), versus 15.9 steps/s for the stateless `cnn3`. A 150k-step run therefore takes ~3.5 hours; the command is in `Quick start` / `快速开始`. `cnn_gru` checkpoints only open with PyTorch installed (the packaged `.exe` excludes torch, so it cannot load them).

#### Training speed (CPU, measured)

`cnn_gru` with batch 64 costs ~40 ms per gradient update, so the single biggest lever is **how often you update**, not the network size:

| Setting | steps/s | note |
| --- | --- | --- |
| `--train-every 1` (default) | **~4** | one full update per env step |
| `--train-every 4` | **~14** | 3.5x — the update cost is amortised over 4 steps |
| `--fast` | **~14** | same as above + 8 torch threads |
| shrink net to 8/32/16+fc128 | no gain | at te=4 the bottleneck is per-step overhead, not the ops |
| `bf16 autocast` | **14x slower** | this CPU has no AVX512-BF16; do not use |

Measured with a prefilled replay buffer, full loop (act + env.step + observe + train every N steps), batch 64, cnn_gru: `te=4 th=4` → 25.5 steps/s (98 min for 150k); `te=8 th=2` → 44.2 steps/s (57 min); `te=4 th=8` → 21.7 steps/s. **More torch threads is worse at batch 64** (th=1 18.1, th=2 22.9, th=4 25.5, th=8 21.7) — small batches cannot feed 8 threads.

Methodology warning: short runs (600–1500 steps) overstate throughput 5–6x because a large share of those intervals predates the replay buffer filling, so no gradient step happens. The numbers above are steady-state, measured over intervals that are entirely inside training. Torch only keeps ~3 threads busy at batch 64, so raising `--threads` buys little; the GUI redraws once per frame regardless, at ~20–28 steps/s.

Trade-off: larger `--train-every` means fewer updates per unit of experience. 4 is the common DQN choice (Atari DQN updates once per 4 frames); 1 is "one update per action".

### Observations

| mode | shape | notes |
| --- | --- | --- |
| `vector` (default for MLP) | 14 | danger straight/right/left at 1 and 2 cells, heading one-hot, food direction |
| `vector_poison` (`--obs-poison`) | 18 | the 14 above + poison direction — poison is otherwise invisible |
| `grid` (CNN) | 4×16×16 | body / head / food / poison planes |
| `flat` (`--obs-flat`) | 256 | whole board flattened, one code per cell. **Measured: does not learn** (0.2 vs 25.6 fruits) — an MLP has no locality, see [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) |

### Rewards

| event | value | flag |
| --- | --- | --- |
| eat food | +8 | `--r-food` |
| new length record *this episode* | +8 | `--r-record` |
| step closer to food | +0.5 / cell | `--r-approach` |
| **being** near the food | +k/step, k·(1 − d/d_max) — full when adjacent, 0 at the far corner | `--r-proximity` (off by default, try 0.02) |
| step closer to poison | −0.1 / cell | `--r-poison-approach` |
| eat poison | −3 | `--r-poison` |
| die to wall / poison shrink | −3 | `--r-death` |
| die to yourself | −5 | `--r-death-self` |
| die with score ≥ 85% of best | +15% of best | `--r-best-ratio` / `--r-best-gain` |

For GRU runs, `--r-proximity 0.02` adds a small per-step bonus for *being* near the fruit (as opposed to `--r-approach`, which pays for *getting* closer). Keep it small: 0.02 means one adjacent step ≈ 1% of a fruit, so the agent still has to eat to make progress. Large values create a farming incentive — sit next to the fruit and never eat — which the environment's no-food patience only partially punishes.

`--reward-scheme ref` enables an alternative inspired by the Apache-2.0 project below (death penalty scaled by snake length, food scaled by length, symmetric distance shaping). It measured **worse** here (22.2 vs 25.6) — see [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

### TensorBoard

```bash
python train.py --policy cnn3 --tb --out runs/tb
tensorboard --logdir runs/tb
```
Scalars: `train/{loss,grad_norm,mean_q,score100,epsilon,sps}` and `eval/{score,max_score,length,death_wall,death_self,death_poison,trunc}`. CSV and PNG curves are still written.

### Live UI

`--speed N` is a **simulation** limit: exactly N environment steps advance per frame (verified by an assertion in `accept.py`), and the board still redraws once per frame. `--speed 0` means "unlimited": each frame spends up to 80% of its time budget stepping. Three windows: resizable game board (scales with the window, never distorts), a separate score-curve window (y-axis fixed 0–255 or auto, toggle with `Y`), and a separate cause-of-death table. The head shows its facing direction via a pupil; the body is a head-to-tail gradient. Closing the app saves weights **and** the ε schedule, so the next launch continues instead of restarting from ε=1.0.

### Build a standalone exe

```bash
python -m PyInstaller --noconfirm --clean --onedir --name SnakeAI \
  --exclude-module torch --exclude-module torch_net --exclude-module matplotlib \
  --paths . app.py
SnakeAI.exe watch                 # GUI (NumPy backend)
SnakeAI.exe play --model runs/live/live.npz
SnakeAI.exe render --model runs/live/live.npz --out demo.gif
```
Output: `dist/SnakeAI/` (~75 MB, exe 5 MB). The packaged build uses the NumPy backend; use the source for GPU.

### Files

| file | role |
| --- | --- |
| `env.py` | 16×16 snake env: rules, rewards, 14/18-dim vector and 4×16×16 grid observations |
| `cnn.py` | hand-written conv/pool/dense with manual backprop (`CNN`, `CNN3`) |
| `nn.py` | MLP + Adam + global-norm clipping |
| `torch_net.py` | optional PyTorch backend, structure-identical to `cnn.CNN3` |
| `agent.py` | Double DQN: replay, n-step, target net, checkpointing |
| `loader.py` | rebuild net+env from a checkpoint's spec |
| `train.py` / `watch_train.py` / `play.py` / `render.py` | headless training / live UI / viewer / GIF export |
| `sanity.py` / `accept.py` | unit assertions / end-to-end acceptance gates |
| `baseline_bfs.py` | non-learning BFS reference (the 72.3 benchmark) |
| `app.py` | single entry point used by the exe |
| `_ast_hash.py` / `_death_analysis.py` / `_autopsy.py` | dev-only diagnostics: comment-only-change verification, death analysis, score distribution |

### License and attribution

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 python-st.

Packaging note: the exe bundles NumPy (BSD-3), Pillow (MIT-CMU) and Tcl/Tk, so their notices must ship with binaries — see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

Inspired by [linyiLYi/snake-ai](https://github.com/linyiLYi/snake-ai) (**Apache-2.0**) for project structure and reward ideas. **No code was copied** — every module here was written from scratch, so no Apache-2.0 notice is required. If you do reuse any of its code, keep its license header and add attribution.

Also: this project is two days of work by me and DSH (DeepSeek, 蓝色大肥鱼).

---

## 中文

### 这是什么

一个从零写的 16×16 贪吃蛇 Double DQN：环境、反向传播、训练循环、三个 tkinter 窗口全部手写，不依赖 gym / stable-baselines。网络有两套可互换后端（手写 NumPy 或 PyTorch，可上 GPU），**权重文件通用**。

### 亮点

| | |
| --- | --- |
| **环境** | 16×16，初始长度 5，果子 +1 格，毒果 −3 格（缩完 <3 死），可设种子复现（`env.py`） |
| **网络** | 三层卷积 `16→64→池化→32→展平 2048→fc256→4`（553,908 参数）；另保留 MLP `14-32-40-32-24-4`（4,004 参数）；可选 **CNN 编码器 + GRU**（`--policy cnn_gru`，仅 torch，有状态） |
| **算法** | Double DQN，回放池 5 万，batch 64，目标网络每 500 梯度步同步，Huber 损失，全局范数裁剪 10，ε 1.0→0.05，可选 n 步回报 |
| **后端** | 手写 NumPy 反向传播 **或** PyTorch（CPU/CUDA/DirectML），同权重数值等价（Q 值差 4.4e-6） |
| **界面** | 实时训练窗口（棋盘随窗口缩放）、独立得分曲线窗口、独立死因统计表、断点续训 |
| **验证** | 56 条单元断言（`sanity.py`）+ 14 项端到端验收（`accept.py`），包含"后端权重互通"、"续训 ε 不回落"和"续训不会覆盖更好的 `best.npz`" |

### 实测成绩（8 核 CPU，无 GPU）

| 配置 | 训练期评估最佳 | 60 局均值 |
| --- | --- | --- |
| 14 维观测 + MLP | 28.30 | 25.1 |
| **39 维**（14 + 5×5 局部视野） | **33.05** | **31.3** |
| CNN+GRU，4×16×16 网格，从零学（15 万步） | 3.15 | 3.5（40 局） |
| CNN+GRU，**先用 BFS 老师预训练**再微调 15 万步 | **21.35** | **20.7**（40 局） |
| BFS 启发式（不学习，参照系） | — | **72.3** |

卡在 25~31 个果子的原因是**95% 的死法是被自己围死，而 14 维观测只看得到眼前 2 格**。同一套奖励下不学习的 BFS 能拿 72.3，所以瓶颈不在奖励，在观测。直接从网格像素学要难得多：从零学时 CNN+GRU 跑 15 万步只有 3.5 个果子；但用 BFS 的动作预训练 100 秒（DAgger）再跑同样的 15 万步 DQN，能到 **20.7** —— 说明网络本身不是瓶颈，样本效率才是。完整 15 组实验记录：[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)。

### 图形启动器（全中文）

```bash
python 启动器.py
```

一个窗口把所有参数都做成输入框（策略、步数、学习率、探索退火、批大小、卷积通道、GRU 维度、各项奖励、奖励缩放、输出目录），两个训练按钮：**开始训练（界面）** 打开 Tk 可视化窗口；**后台训练** 无界面全速跑，日志实时流进右侧面板。两者**随时可切换**：启动器会先停掉当前训练并同步存档（live.npz 与 last.npz 互转），另一种方式于是接着同一份权重继续。启动器会把拼出的**完整命令行打在日志第一行**，所以"窗口里做的"和"命令行做的"永远不会是两套东西；训练日志（全中文）实时流进右侧面板。`accept.py` 会把启动器拼出的命令行再喂给 `train.py --help`，确保它输出的每个参数都真实存在。

### 快速开始

```bash
git clone https://github.com/python-st/snake-ai.git
cd snake-ai
pip install numpy pillow            # 必需
pip install torch tensorboard       # 可选：GPU/CPU 训练后端 + 曲线

python sanity.py                    # 56 条正确性断言
python accept.py                    # 14 项端到端验收

python train.py --policy cnn3 --steps 200000 --out runs/dqn   # 训练
python watch_train.py --fresh                                  # 实时训练界面
python play.py --model runs/dqn/best.npz                       # 观看 / 自己玩
python render.py --model runs/dqn/best.npz --out demo.gif      # 导出 GIF
```

### 网络结构

```
输入 4 × 16 × 16            通道: 蛇身 / 蛇头 / 果子 / 毒果
  conv3×3 16 通道 → ReLU
  conv3×3 64 通道 → ReLU
  maxpool 2×2     → 8 × 8 × 64
  conv3×3 32 通道 → ReLU     → 8 × 8 × 32 = 2048
  展平 2048 → 全连接 256 → ReLU → 全连接 4   (Q 值, 不加 softmax)
```

`--policy mlp` 保留 14 维向量网络；`--policy cnn3 --backend torch --device cuda` 把同一个卷积网络放到 GPU 上。
实测速度：NumPy 5.3 步/秒，torch-CPU 15.9 步/秒，MLP 约 700~1200 步/秒。

#### CNN 编码器 + GRU（`--policy cnn_gru`）

```
4×16×16 → conv16 → conv64 → 池化 → conv32 → 展平 2048 → 全连接 256 → ReLU
        → GRU(256) → 全连接 4
```

GRU 让策略变成**有状态**的：Q(s_t) 依赖这一局的整段历史，而不只是当前一帧。这带来三条必须在代码里守住的约束，每条都有断言（`sanity.py`）：

1. **隐藏状态是转移的一部分**：回放池把 `(h_t, h_{t+1})` 和 `(s_t, a_t, r_t, s_{t+1})` 存在一起。少了它，目标网络会把"有记忆的状态"当成"刚开局"来估值 —— 目标静默算错，而且 loss 不会爆，只是学不会。
2. **探索时隐藏状态也要推进**：`act()` 每次都跑前向；ε 随机动作同样要让记忆往前走一步，否则这一局之后所有 `h` 全部错位。
3. **每局结束清零**：否则上一局的记忆会漏进下一局。

已知取舍：这是 R2D2 的 *stored-state* 做法 —— 重放的样本带着"采集当时"的隐藏状态，策略漂移后它会偏旧。burn-in 能缓解，这里没做，因为每批要多跑一次序列前向，而这台机器只有 CPU。

CPU 实测端到端 **12 步/秒**（GRU 256、batch 64），无状态的 `cnn3` 是 15.9 步/秒。所以 15 万步约 3.5 小时，命令放在「快速开始」里。`cnn_gru` 的权重必须在装了 PyTorch 的环境里打开（打包的 `.exe` 排除了 torch，打不开这类存档）。

#### 训练速度（CPU 实测）

`cnn_gru` 在 batch 64 下一次梯度更新要 ~40 ms，所以**最大的杠杆是"多久更新一次"，不是网络多大**：

| 配置 | 步/秒 | 说明 |
| --- | --- | --- |
| `--train-every 1`（默认） | **~4** | 每个环境步都做一次完整更新 |
| `--train-every 4` | **~14** | 3.5 倍 —— 一次更新的成本摊到 4 步上 |
| `--fast` | **~14** | 上面那条 + 8 个 torch 线程 |
| 把网络缩到 8/32/16+fc128 | 无收益 | te=4 时瓶颈是每步固定开销，不是算子 |
| `bf16 自动混合精度` | **慢 14 倍** | 这台 CPU 没有 AVX512-BF16，别开 |

用「预填满回放池 + 完整循环（act + env.step + observe + 每 N 步训练）」实测，batch 64、cnn_gru：`te=4 th=4` → 25.5 步/秒（15 万步 98 分钟）；`te=8 th=2` → 44.2 步/秒（57 分钟）；`te=4 th=8` → 21.7 步/秒。**batch 64 下线程越多越慢**（th=1 18.1、th=2 22.9、th=4 25.5、th=8 21.7），小批量喂不饱 8 个线程。

测法警告：600~1500 步的短跑会把吞吐虚高 5~6 倍，因为那段区间里回放池还没攒够 64 条，相当一部分步根本没做梯度更新。上表是稳态数据，区间完全落在训练中。batch 64 下 torch 只跑得满约 3 个线程，所以加 `--threads` 收益很小；界面每帧只重绘一次，实测约 20~28 步/秒。

代价：`--train-every` 越大，单位经验得到的更新次数越少。4 是 DQN 的常见选择（Atari DQN 每 4 帧更新一次）；1 等于"每个动作都学一次"。

### 观测

| 模式 | 形状 | 说明 |
| --- | --- | --- |
| `vector`（MLP 默认） | 14 | 直/右/左 前 1 格与 2 格危险、朝向 one-hot、果子方向 |
| `vector_poison`（`--obs-poison`） | 18 | 上面 14 位 + 毒果方向（否则毒果不可见） |
| `grid`（CNN） | 4×16×16 | 蛇身/蛇头/果子/毒果 四个平面 |
| `flat`（`--obs-flat`） | 256 | 整盘摊平, 每格一个编码。**实测学不动**（0.2 vs 25.6 个果子）—— MLP 没有局部性, 详见 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) |

### 奖励

| 事件 | 值 | 参数 |
| --- | --- | --- |
| 吃到果子 | +8 | `--r-food` |
| 长度突破本局纪录 | +8 | `--r-record` |
| 靠近好果子 | +0.5/格 | `--r-approach` |
| **离得近就**加分 | +k/步，k·(1 − d/d_max)：贴身给满、对角最远给 0 | `--r-proximity`（默认关，建议 0.02） |
| 靠近坏果子 | −0.1/格 | `--r-poison-approach` |
| 吃毒果本体 | −3 | `--r-poison` |
| 撞墙 / 毒果缩死 | −3 | `--r-death` |
| 撞自己 | −5 | `--r-death-self` |
| 死亡时成绩 ≥ 历史最高 85% | +历史最高 × 15% | `--r-best-ratio` / `--r-best-gain` |

GRU 跑法推荐加 `--r-proximity 0.02`：它奖励「**当前**离果子近」（`--r-approach` 奖励的是「**这一步**靠近了」）。必须给小值：0.02 表示贴身站一步约等于一颗果子的 1%，策略仍要靠吃果子推进；给大了会诱导「贴着果子绕圈不吃」——环境的无进食耐心只能部分约束这种行为。

`--reward-scheme ref` 可切换到借鉴参考项目的方案（死亡惩罚随蛇长缩放、果子随蛇长增值、距离塑形对称）。实测在这套设定里**更差**（22.2 vs 25.6），详见 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)。

### TensorBoard

```bash
python train.py --policy cnn3 --tb --out runs/tb
tensorboard --logdir runs/tb
```
标量：`train/{loss,grad_norm,mean_q,score100,epsilon,sps}` 与 `eval/{score,max_score,length,death_wall,death_self,death_poison,trunc}`；同时仍写 CSV 与 PNG 曲线。

### 实时界面

`--speed N` 是**仿真限速**：每帧严格推进 N 个环境步（`accept.py` 里有断言守着），棋盘仍然每帧只重绘一次。`--speed 0` 才是「不限速」：每帧在 80% 的时间预算内能走多少走多少。三个窗口：可缩放棋盘（随窗口自适应、不变形）、独立的得分曲线窗口（纵轴固定 0~255 或自适应，按 `Y` 切换）、独立的死因统计表。蛇头用瞳孔指示朝向，蛇身从头到尾渐变。关闭时同时保存权重**和 ε 调度**，下次启动接着练，不会退回 ε=1.0 重新开始。

### 打包 exe

```bash
python -m PyInstaller --noconfirm --clean --onedir --name SnakeAI \
  --exclude-module torch --exclude-module torch_net --exclude-module matplotlib \
  --paths . app.py
SnakeAI.exe watch                 # 训练界面（NumPy 后端）
SnakeAI.exe play --model runs/live/live.npz
SnakeAI.exe render --model runs/live/live.npz --out demo.gif
```
产物在 `dist/SnakeAI/`（约 75 MB，主 exe 5 MB）。打包版走 NumPy 后端；要 GPU 请从源码运行。

### 文件

| 文件 | 作用 |
| --- | --- |
| `env.py` | 16×16 环境：规则、奖励、14/18 维向量与 4×16×16 网格观测 |
| `cnn.py` | 手写卷积/池化/全连接及反向传播（`CNN`、`CNN3`） |
| `nn.py` | MLP + Adam + 全局范数裁剪 |
| `torch_net.py` | 可选 PyTorch 后端，与 `cnn.CNN3` 结构完全一致 |
| `agent.py` | Double DQN：回放池、n 步回报、目标网络、存档 |
| `loader.py` | 按权重里的 spec 重建网络与环境 |
| `train.py` / `watch_train.py` / `play.py` / `render.py` | 无界面训练 / 实时界面 / 观看 / 导出 GIF |
| `sanity.py` / `accept.py` | 单元断言 / 端到端验收 |
| `baseline_bfs.py` | 不学习的最短路参照（那个 72.3） |
| `app.py` | 打包用的统一入口 |
| `_ast_hash.py` / `_death_analysis.py` / `_autopsy.py` | 开发用诊断脚本：注释改动校验、死法分析、分数分布 |

### 许可与致谢

MIT，见 [LICENSE](LICENSE)。Copyright (c) 2026 python-st。

打包说明：exe 里含 NumPy(BSD-3)、Pillow(MIT-CMU)、Tcl/Tk，分发二进制时需附带其许可文本，见 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)。

项目结构与奖励思路参考了 [linyiLYi/snake-ai](https://github.com/linyiLYi/snake-ai)（**Apache-2.0**）。**没有复制其任何代码** —— 本仓库每个模块都是从零写的，因此不需要附带 Apache-2.0 声明。若你复用了它的代码，请保留其许可头部并注明来源。
此外，这个项目是我和DSH（蓝色大肥鱼）2天的成果。
