"""Kick-start: 用 BFS 当老师, 把 CNN+GRU 预训练成"会看棋盘、会走", 再交给 DQN 微调。

为什么需要它: 15 万环境步从零学只到 3.5 分, 中途再加 15 万次更新反而掉到 1.70
(docs/EXPERIMENTS.md 第 13/14 节, 价值膨胀)。但同一结构做监督学习, 800 次更新就能把 BFS
的动作模仿到 85% —— 表示没问题, 是 DQN 的样本效率不够。kick-start 把"认出该往哪走"这一课
交给老师, DQN 只负责把 Q 的绝对尺度校到真实回报上。

关键细节(踩过的坑):
1. 只喂老师自己的轨迹不行: 89% 模仿准确率的策略实战只有 3.5 分 —— 学生一步走偏就进入
   老师没教过的状态, 误差复合放大。所以用 DAgger: 每轮让学生自己走, 边走边让老师标注。
2. 隐藏状态必须和它自己走的时候一致: CNN+GRU 是有状态的, 训练样本里的 h 要按"网络自己
   顺序走过这条轨迹"算出来, 不能全给 0 —— 实测全给 0 时带记忆实测 2.1 / 每步清零 5.0,
   而 DAgger 用真实 h 训练后两者一致。

两步(第二步就是普通的 train.py 续训, 权重格式完全一样):
  1) python kickstart.py --out runs/kick_v1
  2) python train.py --policy cnn_gru --backend torch --device cpu --resume \\
         --steps 150000 --train-every 4 --threads 4 --out runs/kick_v1

注意: 这是**带老师**的初始化, 和"从零自己学"是两回事, 实验记录里必须分开写。
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from agent import DQNAgent
from baseline_bfs import choose_action
from env import SnakeEnv


def parse_args():
    p = argparse.ArgumentParser(description="用 BFS 的动作监督预训练 CNN+GRU, 给 DQN 当起点")
    p.add_argument("--episodes", type=int, default=10, help="让 BFS 自己玩多少局(它的轨迹很长, 每局约 1000 步)")
    p.add_argument("--random-episodes", type=int, default=6,
                   help="再让蛇随机走多少局, 用 BFS 标注这些'老师不会走到'的状态, 覆盖得更广")
    p.add_argument("--rounds", type=int, default=3, help="DAgger 轮数: 学生走 -> 老师标 -> 再训")
    p.add_argument("--round-episodes", type=int, default=10, help="每轮让学生自己玩多少局")
    p.add_argument("--updates", type=int, default=600, help="每轮的梯度步数")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3, help="预训练用的学习率(监督任务可以比 DQN 大)")
    p.add_argument("--c1", type=int, default=16)
    # 必须与 train.py 的 --c2 默认值一致 (64), 否则续训时形状不匹配:
    # 存档里是 c2=32 而 train.py 默认建 64 的网络, load 会直接报 conv2.weight 形状错。
    p.add_argument("--c2", type=int, default=64)
    p.add_argument("--c3", type=int, default=32)
    p.add_argument("--fc", type=int, default=256)
    p.add_argument("--gru", type=int, default=256)
    # 下面四个只影响"存进存档的调度", 决定第 2 步续训时用什么 lr / ε 曲线
    p.add_argument("--save-lr", type=float, default=3e-4)
    p.add_argument("--eps-start", type=float, default=0.1)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-decay", type=int, default=60000)
    p.add_argument("--q-scale", type=float, default=20.0,
                   help="把预训练后 Q 的绝对尺度拉到这个量级(不改变动作排序), 免得 DQN 一上来被 O(50) 的目标打懵")
    p.add_argument("--eval-episodes", type=int, default=20, help="预训练完用贪婪策略实测多少局")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/kick_v1")
    return p.parse_args()


class Data:
    """(观测, 进入这步时的隐藏状态, 老师的动作) 三元组, 只追加。"""

    def __init__(self):
        self.X, self.H, self.Y = [], [], []

    def add(self, obs, h, label):
        self.X.append(np.asarray(obs, dtype=np.float32))
        self.H.append(np.asarray(h, dtype=np.float32))
        self.Y.append(int(label))

    def __len__(self):
        return len(self.Y)

    def arrays(self):
        return np.asarray(self.X), np.asarray(self.H), np.asarray(self.Y)


def teacher_label(env):
    return int(choose_action(env))


def rollout(env, net, episodes, seed, mode, data: Data, rng=None):
    """跑若干局并让老师标注每一步。

    mode="bfs"    : 老师走, 轨迹是老师的分布(长而稳), h 由网络顺序算出来
    mode="random" : 随机走, 覆盖"老师不会走到"的状态, 标签仍取老师在那一步会走的动作
    mode="student": 学生按当前网络的贪婪动作走, DAgger 的核心 —— 训练分布跟着学生走
    """
    gru = net.gru
    for ep in range(episodes):
        obs = env.reset(seed=seed + ep)
        h = np.zeros((1, gru), dtype=np.float32)
        done = False
        while not done:
            label = teacher_label(env)
            data.add(obs, h[0], label)
            if mode == "bfs":
                a = label  # 轨迹由老师走: 采集的就是老师的高质量状态分布
            elif mode == "random":
                a = int(rng.integers(4))
            else:  # student: 走学生自己的贪婪动作, 训练分布跟着学生走 (DAgger 的核心)
                q, h = net.forward_h(obs[None, ...], h)
                a = int(np.argmax(q[0]))
                if rng is not None and rng.random() < 0.1:
                    a = int(rng.integers(4))  # 10% 随机: 让学生的状态分布再宽一点
            # 老师/随机轨迹上, h 也必须按网络自己的视角顺序推进, 否则样本里的 h 和它自己的历史对不上
            if mode != "student":
                _, h = net.forward_h(obs[None, ...], h)
            obs, _r, done, _info = env.step(a)


def train(net, data: Data, updates, batch_size, lr, rng, tag):
    X, H, Y = data.arrays()
    n = len(Y)
    cut = int(n * 0.9)
    perm = rng.permutation(n)
    tr, va = perm[:cut], perm[cut:]
    Xt = torch.as_tensor(X[tr])
    Ht = torch.as_tensor(H[tr])
    Yt = torch.as_tensor(Y[tr])
    Xv = torch.as_tensor(X[va])
    Hv = torch.as_tensor(H[va])
    Yv = torch.as_tensor(Y[va])
    opt = torch.optim.Adam(net.model.parameters(), lr=lr)
    best = 0.0
    for it in range(updates + 1):
        idx = rng.integers(0, len(tr), size=batch_size)
        q, _ = net.model(Xt[idx], Ht[idx])
        loss = F.cross_entropy(q, Yt[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it % 200 == 0 or it == updates:
            with torch.no_grad():
                qv, _ = net.model(Xv, Hv)
                acc = float((qv.argmax(1) == Yv).float().mean())
            best = max(best, acc)
            print(f"  [{tag}] 第 {it:4d} 步  CE {loss.item():.4f}  验证准确率 {acc:.3f}  样本 {n}")
    return best


def measure(env, net, episodes, seed, explore=0.0, rng=None):
    scores = []
    for k in range(episodes):
        obs = env.reset(seed=seed + k)
        h = np.zeros((1, net.gru), dtype=np.float32)
        done = False
        info = {"score": 0}
        while not done:
            q, h = net.forward_h(obs[None, ...], h)
            a = int(np.argmax(q[0]))
            if explore > 0.0 and rng is not None and rng.random() < explore:
                a = int(rng.integers(4))
            obs, _r, done, info = env.step(a)
        scores.append(info["score"])
    s = np.array(scores)
    return float(s.mean()), float(np.median(s)), int(s.max())


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    env = SnakeEnv(obs_mode="grid", seed=args.seed)
    ag = DQNAgent(
        env.obs_shape, policy="cnn_gru", backend="torch", device="cpu",
        cnn_c1=args.c1, cnn_c2=args.c2, cnn_c3=args.c3, cnn_fc=args.fc,
        cnn_gru_hidden=args.gru, lr=args.lr, batch_size=args.batch_size,
        eps_start=args.eps_start, eps_end=args.eps_end, eps_decay=args.eps_decay,
        seed=args.seed,
    )
    net = ag.online
    data = Data()

    # 第 0 轮的数据: 老师的轨迹 + 随机策略覆盖到的状态, 都用 BFS 标注
    rollout(env, net, args.episodes, args.seed, "bfs", data, rng)
    rollout(env, net, args.random_episodes, args.seed + 5000, "random", data, rng)
    print(f"[采集] 老师 {args.episodes} 局 + 随机 {args.random_episodes} 局 -> {len(data)} 个样本 "
          f"({time.time() - t0:.0f}s)")
    best = train(net, data, args.updates, args.batch_size, args.lr, rng, "第 0 轮")
    mean, med, mx = measure(env, net, args.eval_episodes, args.seed + 100)
    print(f"[第 0 轮] 模仿准确率 {best:.3f}, 贪婪实测 平均 {mean:.1f} 中位 {med:.0f} 最高 {mx}")

    # DAgger: 学生自己走 -> 老师标注它遇到的每一步 -> 加入数据集继续训
    for r in range(1, args.rounds + 1):
        rollout(env, net, args.round_episodes, args.seed + 1000 * r, "student", data, rng)
        best = train(net, data, args.updates, args.batch_size, args.lr, rng, f"第 {r} 轮")
        mean, med, mx = measure(env, net, args.eval_episodes, args.seed + 100)
        print(f"[第 {r} 轮] 样本 {len(data)}, 模仿准确率 {best:.3f}, "
              f"贪婪实测 平均 {mean:.1f} 中位 {med:.0f} 最高 {mx}  ({time.time() - t0:.0f}s)")

    mean, med, mx = measure(env, net, args.eval_episodes, args.seed + 100)
    print(f"[实测] 预训练策略 {args.eval_episodes} 局: 平均 {mean:.1f} 中位 {med:.0f} 最高 {mx} "
          f"(BFS 老师约 72)")

    # Q 的绝对尺度: 交叉熵只关心排序, 学出来的 Q 可能整体偏小/偏大。
    # DQN 的目标是 O(10) 量级(吃果子 +8), 这里把输出层线性缩放一下, 让起点就近, 不改排序。
    X, H, _Y = data.arrays()
    with torch.no_grad():
        q_all, _ = net.model(torch.as_tensor(X), torch.as_tensor(H))
        cur = float(q_all.abs().mean())
        k = args.q_scale / max(cur, 1e-6)
        net.model.out.weight.mul_(k)
        net.model.out.bias.mul_(k)
        q_all, _ = net.model(torch.as_tensor(X), torch.as_tensor(H))
    print(f"[预训练] Q 尺度: 平均 |Q| {cur:.2f} -> {float(q_all.abs().mean()):.2f} (输出层 ×{k:.2f}, 排序不变)")

    # 存档里的调度: lr 用 DQN 的值而不是预训练用的 1e-3; ε 从 0.1 起, 避免一上来就把学到的策略冲掉
    for g in net.opt.param_groups:
        g["lr"] = args.save_lr
    ag.env_steps = 0
    ag.updates = 0
    ag.save(os.path.join(args.out, "last.npz"))
    # best.npz 也放预训练权重: 续训时 train.py 会拿它当"历史最佳分", 只有微调真的更强才会覆盖
    ag.save(os.path.join(args.out, "best.npz"))

    meta = {
        "episodes": args.episodes, "random_episodes": args.random_episodes,
        "dagger_rounds": args.rounds, "samples": len(data), "updates_per_round": args.updates,
        "eval_mean": mean, "eval_median": med, "eval_max": mx,
        "q_scale_k": k, "imitation_acc_val": best,
        "note": "带 BFS 老师监督 + DAgger 的初始化; 与从零学习的实验不可直接比较",
        # 把网络尺寸一起写进命令: 万一以后改了默认值, 这条命令仍然能加载这份存档
        "arch": {"c1": args.c1, "c2": args.c2, "c3": args.c3, "fc": args.fc, "gru": args.gru},
        "next": ("python train.py --policy cnn_gru --backend torch --device cpu --resume "
                 f"--c1 {args.c1} --c2 {args.c2} --c3 {args.c3} --fc {args.fc} --gru {args.gru} "
                 "--steps 150000 --train-every 4 --threads 4 --out " + args.out),
    }
    with open(os.path.join(args.out, "kickstart.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[完成] 权重 -> {args.out}\\last.npz / best.npz, 元数据 -> kickstart.json, 用时 {time.time() - t0:.0f}s")
    print(f"[下一步] {meta['next']}")


if __name__ == "__main__":
    main()
