"""用一个权重跑 N 局贪婪, 给出可靠的分数分布 (单局最高分噪声太大)。

用法: python eval_model.py runs/n5/best.npz --episodes 60
"""
from __future__ import annotations

import argparse

import numpy as np

from loader import load_agent, make_env


def main():
    # 用 60 局均值而不是"单局最高分": 同一权重 60 局里最高能到 45、均值只有 25,
    # 单局最高分的方差足以让人误判"模型进步了/退化了"。
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--seed", type=int, default=900)
    args = ap.parse_args()
    ag = load_agent(args.model)
    env = make_env(args.model, seed=args.seed)
    scores, deaths = [], []
    for k in range(args.episodes):
        obs = env.reset(seed=args.seed + k)
        done = False
        info = {"score": 0}
        while not done:
            obs, _r, done, info = env.step(int(np.argmax(ag.q_values(obs))))
        scores.append(info["score"])
        deaths.append(info.get("death") or "trunc")
    s = np.array(scores)
    print(
        f"{args.model:22s} 平均 {s.mean():5.1f} 中位 {np.median(s):4.0f} "
        f"最高 {s.max():3d} p90 {np.percentile(s, 90):4.0f} 自杀 {deaths.count('self')}/{len(deaths)}"
    )


if __name__ == "__main__":
    main()
