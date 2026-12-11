"""用训练好的策略跑真实对局, 逐帧核对奖励分解, 并检查有没有"原地抖动刷分"。

用法: python verify_rewards.py --model runs/dqn/best.npz --episodes 20
"""

from __future__ import annotations

import argparse
import numpy as np

from loader import load_agent, make_env


def dist(a, b) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def audit(model: str, episodes: int = 20, seed: int = 777) -> dict:
    """跑 episodes 局贪婪对局, 逐帧重算奖励并与实际奖励对账。

    对账方式: 每一步先用"移动前的环境状态"独立推一遍奖励公式, 再和 env.step() 的真实返回比。
    这样能抓到"实现和规格不一致"以及"某条奖励在特定分支下漏给/多给"——
    这两类错误不会让训练崩, 只会让学出来的行为慢慢偏离设计意图。
    固定 seed 是为了让这个函数可复现: 同一权重每次都跑同一批对局。
    """
    agent = load_agent(model)
    env = make_env(model, seed=seed)

    mismatch = 0
    checked = 0
    events = {"food": 0, "record": 0, "poison": 0, "death": 0, "death_self": 0, "approach_steps": 0}
    hist = 0  # 独立的"历史最高"镜像: 用来验证 env 内部的 history_best 是否按同一规则更新
    shaping = {"food": 0.0, "poison": 0.0}
    steps_all, scores, truncs, deaths = [], [], 0, []

    for k in range(episodes):
        obs = env.reset(seed=seed + k)
        done = False
        steps = 0
        while not done:
            # 必须在 step() 之前拍照: 吃到果子时 step 会立刻重置 food 位置,
            # 吃到毒果时会把 poison 置 None。用 step 之后的位置去重算距离塑形, 算出来的是
            # "离新果子多远", 和实际奖励毫无关系 —— 这是这类对账最容易写错的地方。
            head = env.body[0]
            food_before, poison_before = env.food, env.poison
            pd_food = dist(head, food_before) if food_before is not None else None
            pd_poison = dist(head, poison_before) if poison_before is not None else None
            max_before = env.max_len
            score_before = env.score   # 缩放系数按"本步开始时的得分"算 (与 env 内部一致)

            obs, r, done, info = env.step(int(np.argmax(agent.q_values(obs))))
            steps += 1
            head = env.body[0]

            # 逐帧重算期望奖励: 死亡当步只给死亡分 (环境里死亡是直接 return 的,
            # 不会叠加靠近塑形), 其余情况按 果子/毒果 + 两个距离塑形 + 长度纪录 逐项加。
            # 得分缩放: 奖励侧 ×(1+k·progress), 惩罚侧 ×(1−k·progress), progress 用"本步开始时"的得分
            prog = min(1.0, score_before / env.score_ref)
            gain = 1.0 + env.score_reward_gain * prog
            pen = max(0.05, 1.0 - env.score_penalty_shrink * prog)

            exp = 0.0
            if info["death"]:
                # 撞自己与撞墙/毒果缩死是两个不同基准; 惩罚再乘以得分缩放; 最后加"达标奖励"(不缩放)
                exp = (env.reward_death_self if info["death"] == "self" else env.reward_death) * pen
                bonus_hist = hist  # 用本局结束前的历史最高做门槛 (与 env 内部顺序一致)
                if bonus_hist > 0 and info["score"] >= env.bonus_best_ratio * bonus_hist:
                    exp += bonus_hist * env.bonus_best_gain
                events["death"] += 1
                events["death_self"] += info["death"] == "self"
            else:
                if info["ate"] == "food":
                    exp += env.reward_food * gain
                    events["food"] += 1
                elif info["ate"] == "poison":
                    exp += env.reward_poison * pen
                    events["poison"] += 1
                if info["ate"] != "food" and food_before is not None:
                    d = pd_food - dist(head, food_before)
                    if d > 0:
                        exp += env.shape_food * d * gain
                        shaping["food"] += env.shape_food * d * gain
                        events["approach_steps"] += 1
                if env.proximity_food and info["ate"] != "food" and env.food is not None:
                    reward_now = dist(head, env.food)
                    if reward_now is not None:
                        exp += env.proximity_food * max(0.0, 1.0 - reward_now / env.max_dist) * gain
                if info["ate"] != "poison" and poison_before is not None:
                    d = pd_poison - dist(head, poison_before)
                    if d > 0:
                        exp += env.shape_poison * d
                        shaping["poison"] += env.shape_poison * d
                if env.max_len > max_before:
                    exp += env.reward_record * gain
                    events["record"] += 1

            checked += 1
            if abs(exp - r) > 1e-5:
                mismatch += 1
                if mismatch <= 3:
                    print(f"  不符: 第 {steps} 步 期望 {exp:.3f} 实际 {r:.3f} ate={info['ate']} death={info['death']}")

        # 每局结束都要更新镜像, 并顺带核对 env 内部值 —— 这条断言能抓到
        # "只在死亡时记账、截断时忘了记账"这类偏差
        hist = max(hist, int(info["score"]))
        assert int(env.history_best) == hist, (env.history_best, hist)
        steps_all.append(steps)
        scores.append(info["score"])
        truncs += bool(info["truncated"])
        deaths.append(info.get("death") or "trunc")

    n = max(1, episodes)
    return {
        "steps_checked": checked,
        "mismatch": mismatch,
        "events": events,
        "shaping": shaping,
        "mean_score": float(np.mean(scores)),
        "mean_steps": float(np.mean(steps_all)),
        "trunc_rate": truncs / n,
        "wall_rate": deaths.count("wall") / n,
        "self_rate": deaths.count("self") / n,
        "poison_rate": deaths.count("poison_shrink") / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/dqn/best.npz")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()
    res = audit(args.model, args.episodes, args.seed)
    ev = res["events"]
    print(f"逐帧核对 {res['steps_checked']} 步, 奖励公式不符 {res['mismatch']} 步")
    print(f"事件: 果子 {ev['food']} 次, 长度突破 {ev['record']} 次, 吃毒果 {ev['poison']} 次, 死亡 {ev['death']} 次")
    print(f"塑形: 靠近好果子 {ev['approach_steps']} 步 共 {res['shaping']['food']:+.1f}, 靠近坏果子 共 {res['shaping']['poison']:+.1f}")
    print(
        f"对局: {args.episodes} 局, 平均 {res['mean_score']:.1f} 个果子, 平均 {res['mean_steps']:.0f} 步; "
        f"死因 墙 {res['wall_rate']:.0%} / 自己 {res['self_rate']:.0%} / 毒果 {res['poison_rate']:.0%} / 截断 {res['trunc_rate']:.0%}"
    )
    if res["mismatch"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
