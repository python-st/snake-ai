"""诊断: 从 4x16x16 网格观测里, 能不能把 BFS 的动作学出来?

背景: cnn3 / cnn_gru 在 2 万步内评估分 0.15~0.35, 贪婪局平均长度 4.6~5.2 (初始长度就是 5),
比随机策略还差 —— 怀疑是"收敛到 Q 恒等"或"观测表示学得太慢"。
这个脚本绕开强化学习, 直接用 BFS 的动作为标签做监督分类:
  能学会 -> 观测/网络表示没问题, 问题在 RL 的探索与价值传播;
  学不会 -> 网格观测缺少朝向等关键信息 (或网络容量/优化有问题), 该改观测。

同时用 14 维向量观测跑同一套标签做对照, 两者的差距就是"观测表示"本身的价值。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from baseline_bfs import choose_action
from env import SnakeEnv


def collect(episodes: int = 40, seed: int = 0):
    """BFS 自己玩, 每个时间步记一份 (网格观测, 向量观测, 它选的动作)。"""
    grid = SnakeEnv(obs_mode="grid", seed=seed)
    vec = SnakeEnv(obs_mode="vector", seed=seed)
    Xg, Xv, Y = [], [], []
    for ep in range(episodes):
        g = grid.reset(seed=seed + ep)
        v = vec.reset(seed=seed + ep)
        done = False
        while not done:
            a = choose_action(grid)  # 用网格那个 env 的内部状态做决策
            assert np.array_equal(grid.body, vec.body), "两个环境必须同步"
            assert grid.dir == vec.dir
            Xg.append(g)
            Xv.append(v)
            Y.append(a)
            g2, _r, done, _i = grid.step(a)
            v2, _r2, done2, _i2 = vec.step(a)
            assert done == done2
            g, v = g2, v2
    return (np.asarray(Xg, dtype=np.float32), np.asarray(Xv, dtype=np.float32),
            np.asarray(Y, dtype=np.int64))


def torch_mlp(obs_dim: int, n_actions: int = 4):
    return torch.nn.Sequential(
        torch.nn.Linear(obs_dim, 32), torch.nn.ReLU(),
        torch.nn.Linear(32, 40), torch.nn.ReLU(),
        torch.nn.Linear(40, 32), torch.nn.ReLU(),
        torch.nn.Linear(32, 24), torch.nn.ReLU(),
        torch.nn.Linear(24, n_actions),
    )


def torch_cnn(c1=16, c2=64, c3=32, fc=1024):
    return torch.nn.Sequential(
        torch.nn.Conv2d(4, c1, 3, padding=1), torch.nn.ReLU(),
        torch.nn.Conv2d(c1, c2, 3, padding=1), torch.nn.ReLU(),
        torch.nn.MaxPool2d(2),
        torch.nn.Conv2d(c2, c3, 3, padding=1), torch.nn.ReLU(),
        torch.nn.Flatten(),
        torch.nn.Linear(c3 * 64, fc), torch.nn.ReLU(),
        torch.nn.Linear(fc, 4),
    )


def fit(net, X, Y, X_val, Y_val, updates: int = 800, lr: float = 3e-4, seed: int = 0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Xt = torch.as_tensor(X)
    Yt = torch.as_tensor(Y)
    Xv = torch.as_tensor(X_val)
    rng = np.random.default_rng(seed)
    for it in range(updates + 1):
        idx = rng.integers(0, len(X), size=64)
        loss = F.cross_entropy(net(Xt[idx]), Yt[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it % 200 == 0:
            with torch.no_grad():
                acc = float((net(Xv).argmax(1) == torch.as_tensor(Y_val)).float().mean())
            print(f"    it {it:4d}  loss {loss.item():.4f}  val_acc {acc:.3f}")


if __name__ == "__main__":
    Xg, Xv, Y = collect()
    n = len(Y)
    cut = int(n * 0.8)
    # 时间顺序切分会有分布漂移; 随机切, 保证训练/验证同分布
    perm = np.random.default_rng(0).permutation(n)
    tr, va = perm[:cut], perm[cut:]
    vals, cnt = np.unique(Y, return_counts=True)
    maj = cnt.max() / n
    print(f"样本 {n}  动作分布 {dict(zip(vals.tolist(), cnt.tolist()))}  多数类基线 acc={maj:.3f}")
    print("前 200 步 BFS 动作 =", Y[:200].tolist()[:20], "...")

    print("\n--- 网格观测 + 卷积 (结构同 TorchCNN3) ---")
    fit(torch_cnn(), Xg[tr], Y[tr], Xg[va], Y[va])
    print("\n--- 14 维向量观测 + MLP (结构同默认 MLP) ---")
    fit(torch_mlp(14), Xv[tr], Y[tr], Xv[va], Y[va])
