"""训练 Double DQN 玩 16x16 贪吃蛇。

用法:
    python train.py --steps 150000 --lr 3e-4 --out runs/dqn
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time

import numpy as np

from agent import DQNAgent
from env import N_ACTIONS, SnakeEnv


def parse_args():
    # 所有超参都从命令行来, 并原样写进 out/config.json:
    # 一次 run 的完整配方 = 代码版本 + config.json + log.csv, 缺一个就复现不了。
    p = argparse.ArgumentParser(description="Double DQN + 16x16 贪吃蛇")
    p.add_argument("--steps", type=int, default=150_000, help="总环境步数")
    p.add_argument("--lr", type=float, default=3e-4)
    # 长跑用的学习率退火: 固定 lr 跑几百万步时 Q 会一直膨胀, 尾巴上评估来回震荡;
    # 退火到一个小值能让它收敛下来。不给 --lr-final 就完全不退火, 老命令的行为不变。
    p.add_argument("--lr-final", type=float, default=None,
                   help="学习率退火终点; 不给则全程恒定 --lr")
    p.add_argument("--lr-schedule", choices=["cosine", "linear"], default="cosine",
                   help="退火曲线 (仅在给了 --lr-final 时生效)")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--buffer-size", type=int, default=50_000)
    p.add_argument("--target-sync", type=int, default=500)
    p.add_argument("--clip-norm", type=float, default=10.0)
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-decay", type=int, default=40_000)
    p.add_argument("--r-scale", type=float, default=1.0,
                   help="奖励整体缩放: 0.1 把 O(10) 拉到 O(1), 配合 --huber 1 才稳定 (不改变最优策略)")
    p.add_argument("--huber", type=float, default=1.0,
                   help="Huber 的 δ: 奖励量级 O(10) 时 δ=1 会让梯度长期停在线性区, 建议 10")
    p.add_argument("--n-step", type=int, default=1, help="n 步回报 (1 = 标准 Double DQN)")
    # --train-every 是拿样本效率换环境吞吐: 每 N 个环境步才做 1 次梯度更新。
    # 同样墙钟时间里能多采 N 倍的新经验 (numpy 环境比前向/反向便宜), 代价是每条经验被用到的次数少 N 倍。
    # CNN 的前向/反向比环境慢一个数量级, 这时调到 4~8 通常净赚; MLP 一般保持 1。
    p.add_argument("--threads", type=int, default=0, help="torch CPU 线程数, 0 = 自动 (核数, 上限 8)")
    p.add_argument("--fast", action="store_true",
                   help="速度预设: train-every 4 + 8 线程 (实测 23 -> 85 步/秒; 每 4 步更新一次)")
    p.add_argument("--train-every", type=int, default=1,
                   help="每 N 个环境步做一次梯度更新 (CNN 慢时调到 4~8 换更高环境吞吐)")
    p.add_argument("--p-poison", type=float, default=0.35)
    p.add_argument("--r-food", type=float, default=8.0, help="吃到果子 (原 5.0)")
    p.add_argument("--r-death", type=float, default=-3.0, help="死亡")
    p.add_argument("--r-approach", type=float, default=0.5, help="靠近好果子")
    p.add_argument("--r-poison-approach", type=float, default=-0.1, help="靠近坏果子")
    p.add_argument("--r-record", type=float, default=8.0, help="长度突破本局纪录")
    p.add_argument("--r-poison", type=float, default=-3.0, help="吃毒果本体 (与撞墙同级)")
    p.add_argument("--r-death-self", type=float, default=-5.0, help="撞自己 (比撞墙更重)")
    p.add_argument("--r-proximity", type=float, default=0.0,
                   help="离果子近就每步给一点: k*(1-d/dmax), 建议 0.01~0.03; 0 = 关闭")
    p.add_argument("--score-ref", type=float, default=50.0, help="得分缩放的参考分 (到它就拉满)")
    p.add_argument("--score-gain", type=float, default=1.0, help="奖励放大系数; 0 = 关闭")
    p.add_argument("--score-shrink", type=float, default=0.7, help="惩罚缩小系数; 0 = 关闭")
    p.add_argument("--reward-scheme", choices=("mine", "ref"), default="mine",
                   help="mine=当前方案; ref=借鉴 snake-ai-master: 死亡惩罚随蛇长放大、果子随蛇长增值、塑形对称")
    p.add_argument("--r-best-ratio", type=float, default=0.85, help="达标奖励门槛: 历史最高 × 该比例")
    p.add_argument("--r-best-gain", type=float, default=0.15, help="达标奖励: 历史最高 × 该系数")
    p.add_argument("--r-space", type=float, default=0.0, help="可达空间每增减一格的奖励")
    p.add_argument("--step-penalty", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--obs-flat", action="store_true",
                   help="256 维整盘观测 (16*16, 每格一个编码), 只对 --policy mlp 有效")
    p.add_argument("--obs-poison", action="store_true",
                   help="把毒果方向加进观测 (14 -> 18 维, 只对 --policy mlp 有效; CNN 网格本来就有毒果通道)")
    p.add_argument("--backend", choices=("numpy", "torch"), default="numpy",
                   help="numpy=手写反向(纯 CPU); torch=PyTorch(可用 GPU)")
    p.add_argument("--device", default="auto", help="torch 后端用: auto/cpu/cuda/dml")
    p.add_argument("--c1", type=int, default=16, help="CNN 第一层卷积通道数")
    p.add_argument("--c2", type=int, default=64, help="CNN 第二层卷积通道数 (与界面训练对齐)")
    p.add_argument("--c3", type=int, default=32, help="cnn3 第三层卷积通道数")
    p.add_argument("--fc", type=int, default=256, help="CNN 全连接宽度; 0 = 展平后直接出 Q 值")
    p.add_argument("--gru", type=int, default=256, help="GRU 隐藏维度 (仅 --policy cnn_gru)")
    p.add_argument("--policy", choices=("mlp", "cnn", "cnn3", "cnn_gru"), default="cnn",
                   help="cnn=4x16x16 网格 -> conv -> 512 全连接; mlp=旧的 14 维")
    p.add_argument("--resume", action="store_true",
                   help="从 <out>/last.npz 继续训练 (步数/epsilon/优化器状态接着上次)")
    p.add_argument("--tb", action="store_true",
                   help="同时写 TensorBoard 日志到 <out>/tb (tensorboard --logdir <out>/tb)")
    p.add_argument("--out", type=str, default="runs/dqn")
    # 日志/评估/存档三个周期都按环境步计; 三者互相整除 (默认 1000 / 5000 / 25000),
    # 评估结果才能稳稳挂到刚写过的那条日志行上。
    p.add_argument("--eval-every", type=int, default=5_000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--log-every", type=int, default=1_000)
    p.add_argument("--save-every", type=int, default=25_000)
    args = p.parse_args()
    # 记下"用户没指定时的默认值", 供 --fast 判断某参数是否被显式改过
    args._defaults = {k: v for k, v in vars(p.parse_args([])).items()}
    return args


# 训练和评估各建一份环境实例 (各自的 rng 和棋盘状态), 所以评估过程不会扰动训练轨迹
def make_env(args, seed):
    return SnakeEnv(
        seed=seed,
        # 观测模式必须与策略配套: cnn 吃 (4, 16, 16) 网格, mlp 吃 14 维向量
        obs_mode=("grid" if args.policy in ("cnn", "cnn3", "cnn_gru")
                  else ("flat" if getattr(args, "obs_flat", False)
                        else ("vector_poison" if getattr(args, "obs_poison", False) else "vector"))),
        p_poison=args.p_poison,
        step_penalty=args.step_penalty,
        reward_food=args.r_food,
        reward_death=args.r_death,
        shape_food=args.r_approach,
        shape_poison=args.r_poison_approach,
        reward_record=args.r_record,
        reward_poison=args.r_poison,
        reward_death_self=args.r_death_self,
        bonus_best_ratio=args.r_best_ratio,
        bonus_best_gain=args.r_best_gain,
        shape_space=args.r_space,
        proximity_food=getattr(args, "r_proximity", 0.0),
        reward_scale=getattr(args, "r_scale", 1.0),
        score_ref=getattr(args, "score_ref", 50.0),
        score_reward_gain=getattr(args, "score_gain", 1.0),
        score_penalty_shrink=getattr(args, "score_shrink", 0.7),
        **(dict(death_scale_len=7.0, food_scale_len=1.0, shape_symmetric=True)
           if getattr(args, "reward_scheme", "mine") == "ref" else {}),
    )


# 评估: 纯贪婪 (ε=0) 跑若干局取均值。为什么不用训练时那个 ε-greedy 分数:
# 它混着随机动作的运气, 换个 ε 就不可比; 而固定 seed 90_000+i 让每次评估都从同一批初始局面出发,
# 不同 step 之间的分数才谈得上比较 —— 否则 best.npz 的判据会跟着评估集的随机漂移一起抖。
def evaluate(agent, args, episodes, seed=90_000):
    env = make_env(args, seed)
    scores, lengths, deaths, stepss = [], [], [], []
    for i in range(episodes):
        # 每局用确定种子: 评估可复现, 也避免第 i 局的难度随机波动影响均值
        obs = env.reset(seed=seed + i)
        agent.reset_hidden()   # 有状态网络: 每局从零状态开始, 否则上一局的记忆会漏进来
        done = False
        info = {}
        t = 0
        # 不设步数上限也不会死循环: 环境里的无进食耐心 (patience + 5*长度) 会把它截断成 done
        while not done:
            obs, _r, done, info = env.step(agent.act(obs, 0.0))
            t += 1
        scores.append(info["score"])
        lengths.append(info["length"])
        stepss.append(t)
        # 截断局的 death 是 None, 归到 trunc 一起统计; 通关 (win, 填满棋盘) 后面也算进 trunc
        deaths.append(info.get("death") or "trunc")
    return {
        # 以 episodes 局均值 score 为准: 单局最高分 (max_score) 波动极大, 一局走运就能刷出 outlier,
        # 拿它去选 best.npz 等于在选运气。默认 10 局, 想要更稳可以调大 (20 局以上均值噪声明显更小)。
        "score": float(np.mean(scores)),
        "steps": float(np.mean(stepss)),
        "max_score": float(np.max(scores)),
        "length": float(np.mean(lengths)),
        # 死因分布是诊断用的: 撞墙比例高 = 边界概念没建立, 撞自己比例高 = 长度上来后前瞻不够,
        # trunc 高 = 学会了原地绕圈不敢去吃, 这时该看的是奖励塑形而不是网络容量。
        "wall": deaths.count("wall") / episodes,
        "self": deaths.count("self") / episodes,
        "poison": deaths.count("poison_shrink") / episodes,
        "trunc": (deaths.count("trunc") + deaths.count("win")) / episodes,
    }


# 用 PIL 手画学习曲线, 不引 matplotlib: 只为一张诊断图, 少一个重依赖。
# 蓝线 = 训练 score 的 100 局滑动均值 (带探索, 天然低于贪婪评估), 红线 = 贪婪评估均值。
def plot_curves(csv_path, png_path):
    from PIL import Image, ImageDraw

    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    # 跳过没有 train_score 的行; 一行可用都没有就返回 False, 由调用方打印 "(no data)"
    rows = [r for r in rows if r.get("train_score") not in (None, "", "nan")]
    if not rows:
        return False

    def smooth(vals, k=5):
        out = []
        for i in range(len(vals)):
            # 尾部滑动平均 (只用当前及之前 k-1 个点), 不做居中窗口, 是为了不"偷看未来":
            # 曲线看起来应当像当时实时能观察到的样子。
            seg = vals[max(0, i - k + 1): i + 1]
            out.append(sum(seg) / len(seg))
        return out

    # 画布尺寸与内边距, 纯展示用; 左侧留 48px 给 y 轴刻度文字
    W, H, pad = 960, 460, 48
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    train = [float(r["train_score"]) for r in rows]
    train = smooth(train)
    ev = [(i, float(r["eval_score"])) for i, r in enumerate(rows) if r.get("eval_score") not in ("", "nan")]
    # y 轴上界取所有数据点的最大值, 并用 1.0 兜底: 免得开局全是 0 分时除零
    peak = max([1.0] + train + [v for _i, v in ev])

    def to_xy(i, v):
        # 横轴是"日志点序号"而不是环境步: 日志间隔固定, 点序号与步数近似线性, 省一次字段解析
        x = pad + (W - 2 * pad) * i / max(1, len(train) - 1)
        y = H - pad - (H - 2 * pad) * v / peak
        return x, y

    d.rectangle([pad, pad, W - pad, H - pad], outline=(210, 210, 210))
    for frac in (0.25, 0.5, 0.75, 1.0):
        _x, y = to_xy(0, peak * frac)
        d.line([pad, y, W - pad, y], fill=(238, 238, 238))
        d.text((6, y - 6), f"{peak * frac:.1f}", fill=(120, 120, 120))

    pts = [to_xy(i, v) for i, v in enumerate(train)]
    if len(pts) > 1:
        d.line(pts, fill=(40, 120, 220), width=2)
    epts = [to_xy(i, v) for i, v in ev]
    if len(epts) > 1:
        d.line(epts, fill=(220, 60, 60), width=2)
    for x, y in epts:
        d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(220, 60, 60))
    d.text((pad, 14), "snake Double-DQN   blue = train score (100-ep avg)   red = greedy eval", fill=(30, 30, 30))
    d.text((pad, H - 30), "train step (log points)", fill=(120, 120, 120))
    img.save(png_path)
    return True


# 训练主循环。单进程、无界面, 产物全落在 --out 目录:
#   config.json (配方) / log.csv (曲线原始数据) / best.npz (贪婪评估最好的那一刻)
#   / last.npz (最新权重, 续训用) / learn.png (学习曲线)
def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "log.csv")

    # TensorBoard 是可选的: 没装就让训练照跑, 只打一行提醒
    writer = None
    if args.tb:
        try:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(os.path.join(args.out, "tb"))
            print(f"[曲线] TensorBoard 日志写入 {os.path.join(args.out, 'tb')}（用 tensorboard --logdir 该目录）")
        except Exception as exc:
            print(f"[提示] TensorBoard 不可用，跳过曲线记录：{exc}")

    # --fast: 只在用户没显式指定时才覆盖, 免得把刻意的实验配置冲掉
    parser_defaults = getattr(args, "_defaults", {})
    if getattr(args, "fast", False):
        if args.train_every == parser_defaults.get("train_every", 1):
            args.train_every = 4
        if getattr(args, "threads", 0) == 0:
            args.threads = min(8, os.cpu_count() or 4)
        # 实测: te=4 时把网络从 16/64/32+fc256 缩到 8/32/16+fc128 只快 2% (83 vs 85 步/秒),
        # 瓶颈已经不在算子而在每步的固定开销 —— 所以不再偷偷缩小网络, 白丢容量。
        print(f"[提速] 每 {args.train_every} 步更新一次，torch 线程 {getattr(args, 'threads', 0)}")


    env = make_env(args, args.seed)
    agent = DQNAgent(
        # 观测形状从环境对象取, 不从 args 猜: 保证网络输入维度与 env 实际输出永远一致
        obs_shape=env.obs_shape,
        policy=args.policy,
        cnn_gru_hidden=getattr(args, "gru", 256),
        threads=getattr(args, "threads", 0),
        cnn_c1=getattr(args, "c1", 16),
        cnn_c2=getattr(args, "c2", 32),
        cnn_c3=getattr(args, "c3", 32),
        cnn_fc=getattr(args, "fc", 512),
        backend=getattr(args, "backend", "numpy"),
        device=getattr(args, "device", "auto"),
        n_actions=N_ACTIONS,  # 4 个动作 (上/右/下/左)
        lr=args.lr,
        gamma=args.gamma,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        target_sync=args.target_sync,
        clip_norm=args.clip_norm,
        eps_start=args.eps_start,
        eps_end=args.eps_end,
        eps_decay=args.eps_decay,
        huber=args.huber,
        n_step=args.n_step,
        seed=args.seed,
    )

    # 显式 reset 一次拿到首帧观测; 种子与构造时相同, 让整条轨迹在给定 seed 下可复现
    obs = env.reset(seed=args.seed)
    agent.reset_hidden()   # 有状态网络: 新一局从零状态起步
    ep_score = 0
    # 最近 100 局的 score 滑窗, 训练曲线画的就是它的均值:
    # 100 是"够平滑"和"看得出近期变化"之间的折中, 再大就会把最近的退步拖没了。
    recent = []
    # 用极小哨兵而不是 None: 第一轮评估无论多差都算刷新, 保证 best.npz 一定会被写出一份
    best_eval = -1e9
    # 吞吐统计的分母是"上一段日志区间"而非整场训练: t0 和 last_total 每次打日志就重置,
    # 所以打印出来的是瞬时 it/s, 比累计平均更能反映当前 (尤其变慢时) 的真实速度。
    last_total = 0.0
    t0 = time.time()
    log_rows = []
    # CSV 列固定; 评估相关的列先留空, 等评估发生时再回填到最近那条日志行
    fields = ["step", "episodes", "eps", "loss", "grad_norm", "mean_q", "train_score", "eval_score", "eval_len", "wall", "self", "poison"]

    # 全量重写 CSV (不是追加): 行数只有几十上百, O(n^2) 完全可以忽略,
    # 换来的是任何时刻磁盘上都是一个完整合法的 CSV —— 中途 Ctrl-C 也不会留下半行坏数据。
    def flush_log():
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(log_rows)

    # 续训: 权重 + 调度 + 进度一起从 last.npz 恢复, 然后再往 args.steps 上叠加
    start_step = 0
    if getattr(args, "resume", False):
        ck = os.path.join(args.out, "last.npz")
        if os.path.exists(ck):
            # 只有用户显式改了 --lr 才覆盖存档里的调度, 否则保持"续训不改变既有配方"
            lr_override = None
            if args.lr != parser_defaults.get("lr"):
                lr_override = args.lr
            agent.load(ck, lr_override=lr_override)
            start_step = agent.env_steps
            # 吞吐统计的基准也要跟着挪: 否则续训的第一条日志会把
            # "0 -> 150000" 这一整段步数当成一个区间的步数, 打出 1580 it/s 这种不可能的数
            last_total = float(start_step)
            t0 = time.time()
            print(f"[续训] {ck}：从第 {start_step} 步接着练，探索率 {agent.epsilon(start_step):.1%}")
            # 历史最佳分必须跨续训保留。best_eval 若从 -1e9 重来, 续训后的第一次评估不管多差都会
            # 判成"刷新", 直接把之前更好的 best.npz 覆盖掉 (实测: 1.2 分的存档被 0.65 覆盖)。
            # 不新增存档字段, 直接把 best.npz 装回来评估一遍, 它的分数就是历史最佳分。
            bp = os.path.join(args.out, "best.npz")
            if os.path.exists(bp):
                try:
                    # 评估会消耗探索用的 RNG 流; 快照/还原 bit generator, 让"续训"之后的随机序列
                    # 与"没有 best.npz 时"完全一致 —— 否则同一个 seed 的续训结果取决于目录里有没有存档。
                    rng_state = agent.rng.bit_generator.state
                    agent.load(bp)
                    best_eval = evaluate(agent, args, args.eval_episodes)["score"]
                    agent.rng.bit_generator.state = rng_state
                    agent.load(ck, lr_override=lr_override)  # best.npz 会带自己的进度字段, 这里拉回来
                    print(f"[续训] 历史最佳分 {best_eval:.2f}（来自 best.npz），"
                          f"续训后要超过它才会覆盖 best.npz")
                except Exception as exc:  # 结构不兼容就当没有历史最佳, 别让续训本身起不来
                    print(f"[续训] 读 best.npz 失败（{exc}），历史最佳分按 -inf 处理")
                    best_eval = -1e9
        else:
            print(f"[续训] 没找到 {ck}，当作从零开始")

    # 续训时把上一段的曲线接回来: log.csv 和 learn.png 记的是"这次 run 从头到尾"的曲线,
    # 不接的话每次续训都会从空 CSV 重写, 之前的曲线就只剩 copy 出来的备份了。
    # 只保留当前定义过的列, 旧 CSV 即使列有增减也不会让 DictWriter 抛错。
    if getattr(args, "resume", False) and os.path.exists(csv_path):
        with open(csv_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                row = {k: r.get(k, "") for k in fields}
                if row.get("step"):
                    log_rows.append(row)
        print(f"[续训] 已有 {len(log_rows)} 行曲线数据，接着画（learn.png 会包含完整历史）")

    # 配方落盘: 必须在 --fast 覆盖之后、续训恢复之后写, 否则记的是"改之前"的值。
    # 实测踩过: 一批 --fast 实验的 config.json 写着 train-every 1, 存档里 updates/env_steps 却是 1/4,
    # 拿这份 config 根本复现不出来 —— 而 config.json 的全部意义就是复现。
    # 续训不覆盖原始配方: config.json 记的是这次 run 开局时的样子, 续训只是它的续集, 另存一份。
    配方 = vars(args).copy()
    配方["start_step"] = int(start_step)          # 本次从第几步开始 (0 = 从零)
    配方["total_steps"] = int(start_step + args.steps)  # 跑完后的总步数, 比"本次预算"更能说明这是一段什么
    cfg_path = os.path.join(args.out, "config.json")
    if getattr(args, "resume", False) and os.path.exists(cfg_path):
        cfg_path = os.path.join(args.out, "config.resume.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(配方, f, ensure_ascii=False, indent=2)

    # 学习率退火: 从 args.lr 走到 args.lr_final, 按"本次这一段"的进度算。
    # 续训重开也从 args.lr 重新走 —— 存档里的 lr 是上次退火到的中间值, 拿它当起点会让第二段一开始就太慢。
    lr0 = float(args.lr)
    lr1 = float(args.lr_final) if args.lr_final is not None else lr0
    lr_txt = "" if args.lr_final is None else f"{lr0:g}→{lr1:g} ({args.lr_schedule})"

    # 起始横幅把"策略/观测形状/学习率/预算/输出目录"打出来, 隔很久翻日志也能一眼认出这份曲线是什么配方
    print(f"[启动] 策略={args.policy} 观测={env.obs_shape} 学习率={args.lr}"
          f"{' 退火 ' + lr_txt if lr_txt else ''} "
          f"本次 {args.steps} 步（到第 {start_step + args.steps} 步）  输出={args.out}")
    # step 是 1-based 的环境步数: 后面所有 step % N 的周期判断都依赖它,
    # 也让 agent.epsilon(step) 的语义直观 (第几步就走多少退火)。
    for step in range(start_step + 1, start_step + args.steps + 1):
        # ε 随与环境交互的步数退火, 与 --train-every 无关
        eps = agent.epsilon(step)
        # 学习率退火: 每步设一次, 代价只是一次浮点赋值
        if args.lr_final is not None:
            frac = min(1.0, max(0.0, (step - start_step) / max(1, args.steps)))
            if args.lr_schedule == "cosine":
                lr_now = lr1 + 0.5 * (lr0 - lr1) * (1.0 + math.cos(math.pi * frac))
            else:
                lr_now = lr0 + (lr1 - lr0) * frac
            agent.set_lr(lr_now)
        a = agent.act(obs, eps)
        nobs, r, done, info = env.step(a)
        # ep_score 只是本局累计得分; 目前只累加不消费 (滑窗用的是局末的 info["score"]), 留着方便调试时看当前局进展
        ep_score += info["score"]
        # done_for_bootstrap 是"自举掩码", 和"本局是否结束"是两件不同的事:
        #   env 的 done 只表示本局到此为止, 里面混了三种情况 —— 撞死 (death=wall/self/poison_shrink)、
        #   超时截断 (truncated=True, 太久没吃到东西)、通关 (death=win, 棋盘填满)。
        # 其中只有撞死是 MDP 意义上的真终止; 截断局和通关局的 s2 并不是"死后的状态", 价值不该被砍成 0,
        # 所以掩码置 0 让它继续自举。反过来, 它俩又确实是本局结束, 所以下面 episode_end 仍传 done。
        done_for_bootstrap = float(done and not info["truncated"])
        # 第 5 个参数是自举掩码 (可能是 0), 第 6 个是本局结束 (可能是 1) —— 在截断处这两个值刚好相反。
        # 这正是 agent.observe 要收两个参数的原因: 掩码决定 TD 目标算不算未来, 结束标志决定 n 步窗口要不要清空。
        agent.observe(obs, a, r, nobs, done_for_bootstrap, episode_end=done)
        # max(1, ...) 防 --train-every 0 除零; out 可能是 None (回放池没攒够 batch, 或这步本来就不训练)
        out = agent.train_step() if step % max(1, args.train_every) == 0 else None
        obs = nobs

        # 局末: 本局 score 进滑窗, 再 reset 开新局。位置必须在 observe 之后 ——
        # 此时 nobs 已经交给回放池 (且 env._obs() 每次返回新数组), 换盘不会污染刚才那条样本。
        if done:
            recent.append(info["score"])
            # 硬截断到 100 局, 与图上的 "100-ep avg" 呼应; 改这个数字要同步改图里的说明文字
            recent = recent[-100:]
            obs = env.reset()
            ep_score = 0

        # 日志区间结束: 顺带算一次瞬时吞吐 it/s (本区间步数 / 本区间墙钟)
        if step % args.log_every == 0:
            elapsed = time.time() - t0
            # max(1e-9, ...) 是除零保护: 理论上 elapsed 不会为 0, 但极快的机器上第一段区间可能非常小
            sps = (step - last_total) / max(1e-9, elapsed)
            last_total = step
            t0 = time.time()
            row = {
                "step": step,
                # 注意这是滑窗内的局数 (上限 100), 不是累计总局数; 小于 100 说明曲线还没热身
                "episodes": len(recent),
                "eps": round(eps, 4),
                # 这一步没做更新 (train_every 未到 / 池子未满) 就写空串, 读 CSV 的一方要能容忍空值
                "loss": round(out["loss"], 5) if out else "",
                "grad_norm": round(out["grad_norm"], 3) if out else "",
                "mean_q": round(out["mean_q"], 4) if out else "",
                "train_score": round(float(np.mean(recent)), 3) if recent else "",
                "eval_score": "",
                "eval_len": "",
                "wall": "",
                "self": "",
                "poison": "",
            }
            log_rows.append(row)
            if writer is not None:
                # 训练期的曲线: 损失/梯度范数/Q 尺度 是判断"学没学"最快的三个量
                if out:
                    writer.add_scalar("train/loss", out["loss"], step)
                    writer.add_scalar("train/grad_norm", out["grad_norm"], step)
                    writer.add_scalar("train/mean_q", out["mean_q"], step)
                if recent:
                    writer.add_scalar("train/score100", float(np.mean(recent)), step)
                writer.add_scalar("train/epsilon", eps, step)
                writer.add_scalar("train/sps", sps, step)
            # 退火时才印学习率: 恒定 lr 的老 run 行格式保持不变, 长跑一眼能看到当前 lr
            cur_lr = f"  学习率 {agent.lr:.1e}" if args.lr_final is not None else ""
            print(
                f"第 {step:>7} 步  探索率 {eps:.1%}  百局均分 {row['train_score']}  "
                f"损失 {row['loss']}  梯度范数 {row['grad_norm']}  Q均值 {row['mean_q']}{cur_lr}  "
                f"{sps:6.0f} 步/秒",
                flush=True,
            )
            # 每个日志点都落盘一次: 否则 log.csv 要等到下一个评估点才更新, 长跑时
            # check_run.py 看到的进度会比日志落后一整个 eval_every (实测 10 万步 ≈ 27 分钟)。
            flush_log()

        # 评估点: 周期性一次 + 训练末尾一次, 保证曲线终点一定有红点
        if step % args.eval_every == 0 or step == args.steps:
            # 贪婪评估, 与训练用的 ε-greedy 彻底分开; 评估期间不更新网络, 也不把评估经历写进回放池
            res = evaluate(agent, args, args.eval_episodes)
            # 把评估结果并回最近一条日志行 (评估周期是日志周期的整数倍);
            # if 是防御: 万一 eval_every < log_every, 那一刻还没有任何日志行可挂。
            if log_rows:
                log_rows[-1].update(
                    eval_score=round(res["score"], 3), eval_len=round(res["length"], 2),
                    wall=round(res["wall"], 2), self=round(res["self"], 2), poison=round(res["poison"], 2),
                )
            if writer is not None:
                writer.add_scalar("eval/score", res["score"], step)
                writer.add_scalar("eval/max_score", res["max_score"], step)
                writer.add_scalar("eval/length", res["length"], step)
                writer.add_scalar("eval/death_wall", res["wall"], step)
                writer.add_scalar("eval/death_self", res["self"], step)
                writer.add_scalar("eval/death_poison", res["poison"], step)
                writer.add_scalar("eval/trunc", res["trunc"], step)
            tag = ""
            # best 的判据是 episodes 局均值, 不是单局最高分 —— 单局分数噪声太大, 拿它选模型等于选运气
            if res["score"] > best_eval:
                best_eval = res["score"]
                agent.save(os.path.join(args.out, "best.npz"))
                tag = "  *最佳*"
            print(
                f"  [评估] 第 {step} 步  贪婪得分 {res['score']:.2f}（单局最高 {res['max_score']:.0f}）"
                f"平均长度 {res['length']:.1f}  死因 撞墙 {res['wall']:.0%} / 撞自己 {res['self']:.0%} / "
                f"吃毒果 {res['poison']:.0%} / 超时 {res['trunc']:.0%}{tag}",
                flush=True,
            )
            flush_log()

        # last.npz 是"随时可续训"的快照 (含 schedule/进度); best.npz 只在评估刷新时写, 用来展示和对局
        if step % args.save_every == 0 or step == args.steps:
            agent.save(os.path.join(args.out, "last.npz"))

    agent.save(os.path.join(args.out, "last.npz"))
    flush_log()
    png = os.path.join(args.out, "learn.png")
    if writer is not None:
        writer.flush()
        writer.close()
    ok = plot_curves(csv_path, png)
    print(f"[完成] 最佳贪婪评估得分 = {best_eval:.2f}；曲线 -> {png if ok else '(无数据)'}")


if __name__ == "__main__":
    main()
