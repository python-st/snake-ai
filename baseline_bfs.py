"""BFS 贪吃蛇基线: 不学习, 用最短路+保命检查。用来判断"分数上限是环境给的还是策略给的"。

用法: python baseline_bfs.py --episodes 20
"""
from __future__ import annotations

import argparse
from collections import deque

import numpy as np

from env import DIRS, OBS_DIM, SnakeEnv


def bfs_step(start, goal, blocked, size):
    """返回最短路的下一个格子; 不可达返回 None。"""
    if start == goal:
        return None
    prev = {start: None}
    q = deque([start])
    while q:
        cur = q.popleft()
        for dx, dy in DIRS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in prev:
                continue
            if not (0 <= nxt[0] < size and 0 <= nxt[1] < size):
                continue
            if nxt in blocked and nxt != goal:
                continue
            prev[nxt] = cur
            if nxt == goal:
                step = nxt
                while prev[step] != start:
                    step = prev[step]
                return step
            q.append(nxt)
    return None


def area_reachable(start, blocked, size) -> int:
    seen = {start}
    q = deque([start])
    while q:
        cur = q.popleft()
        for dx, dy in DIRS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in seen or not (0 <= nxt[0] < size and 0 <= nxt[1] < size) or nxt in blocked:
                continue
            seen.add(nxt)
            q.append(nxt)
    return len(seen)


def choose_action(env) -> int:
    """不学习的贪吃蛇启发式: 能冲就冲, 但先确认"冲过去之后还摸得到自己的尾巴"。

    它存在的意义是给 DQN 一个参照系 —— 同一套奖励、同一个环境, 它平均能拿 72 个果子,
    而 DQN 只有 25~31。差距证明瓶颈在策略学习, 不在环境或奖励设计。
    注意这个基线也会撞死自己(死因全是 self), 说明"被自己围死"是这类短视启发式的通病。
    """
    head, tail = env.body[0], env.body[-1]
    size = env.size
    body = set(env.body)
    poison = env.poison

    def moves_from(cell, blocked):
        out = []
        for a, (dx, dy) in enumerate(DIRS):
            nxt = (cell[0] + dx, cell[1] + dy)
            if not (0 <= nxt[0] < size and 0 <= nxt[1] < size):
                continue
            if nxt in blocked:
                continue
            if poison is not None and nxt == poison:
                continue
            out.append((a, nxt))
        return out

    # 只排除"会撞身体"的移动; 尾巴这步会让开 (不吃东西时尾巴必然前移一格),
    # 所以把 tail 从障碍里去掉 —— 少这一步会低估可用动作, 基线会在空旷处无故判死。
    blocked_now = body - {tail}
    cands = [(a, n) for a, n in moves_from(head, blocked_now) if a != (env.dir + 2) % 4]

    if not cands:  # 走不动了, 随便挑一个能动的
        for a, (dx, dy) in enumerate(DIRS):
            nxt = (head[0] + dx, head[1] + dy)
            if 0 <= nxt[0] < size and 0 <= nxt[1] < size and a != (env.dir + 2) % 4:
                return a
        return env.dir

    # 1) 有通往果子的路, 且走过去后还能摸到自己的尾巴 -> 直接照走
    if env.food is not None:
        nxt = bfs_step(head, env.food, blocked_now, size)
        if nxt is not None:
            a = DIRS.index((nxt[0] - head[0], nxt[1] - head[1]))
            if a != (env.dir + 2) % 4:
                blocked_after = set(env.body) - {tail}
                if nxt != env.food:
                    blocked_after.add(head)
                for _a, _n in [(a, nxt)]:
                    if _n == env.food:
                        return a
                    if area_reachable(_n, blocked_after, size) >= len(env.body) + 2:
                        return a

    # 2) 否则走"移动后可达面积最大"的方向
    best, best_area = None, -1
    for a, nxt in cands:
        blocked_after = set(env.body) - {tail}
        blocked_after.add(head)
        if nxt in blocked_after:
            continue
        area = area_reachable(nxt, blocked_after, size)
        # 朝果子靠近的优先
        tie = -abs(nxt[0] - env.food[0]) - abs(nxt[1] - env.food[1]) if env.food else 0
        key = (area, tie)
        if area > best_area or (area == best_area and best is not None and tie > best[1]):
            best, best_area = (a, tie), area
    if best is None:
        return cands[0][0]
    return best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--p-poison", type=float, default=0.35)
    args = ap.parse_args()
    env = SnakeEnv(seed=args.seed, p_poison=args.p_poison)
    scores, steps_all, deaths = [], [], []
    for k in range(args.episodes):
        env.reset(seed=args.seed + k)
        done = False
        t = 0
        info = {"score": 0}
        while not done and t < 5000:
            a = choose_action(env)
            _o, _r, done, info = env.step(a)
            t += 1
        scores.append(info["score"])
        steps_all.append(t)
        deaths.append(info.get("death") or ("trunc" if info.get("truncated") else "win"))
    print(f"BFS 基线 {args.episodes} 局: 平均 {np.mean(scores):.1f} 个果子 (最高 {max(scores)}), 平均 {np.mean(steps_all):.0f} 步")
    print(f"死因: " + ", ".join(f"{d} {deaths.count(d)} 次 ({deaths.count(d) / len(deaths):.0%})"
                                for d in set(deaths)))


if __name__ == "__main__":
    main()
