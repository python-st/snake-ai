"""死法诊断: 死亡那一步, 有没有安全动作? 观测里有没有提前标出危险?

- 若"看得到危险还是撞上去" -> 信息够, 是学不好 (优化/信度分配)
- 若"没有安全动作" -> 是被自己身体围死, 死因在更早的几步, 需要更大的视野
"""
import numpy as np
from agent import DQNAgent
from env import DIRS, OBS_DIM, N_ACTIONS, SnakeEnv

ag = DQNAgent(obs_dim=OBS_DIM, n_actions=N_ACTIONS, seed=0)
ag.load("runs/dqn/best.npz")
env = SnakeEnv(seed=900)

# 两个关键统计:
#   1. 死亡那一步还有没有安全动作 -> 判断"临门失误"还是"早已被困"
#   2. 观测里有没有把致命方向标成危险 -> 判断是"看不见"还是"看得见但选了死"
# 这两个数字直接把问题定位在 感知 / 信用分配 上, 比调参猜快得多。

seen_flagged = 0
had_safe = 0
safe_counts = []
deaths = 0
for k in range(60):
    obs = env.reset(seed=900 + k)
    done = False
    info = {"score": 0}
    while not done:
        # 死亡前一步的状态
        prev_obs, prev_dir = obs, env.dir
        head = env.body[0]
        body = set(env.body)
        tail = env.body[-1]
        # 每个动作是否致命
        fatal = {}
        for a, (dx, dy) in enumerate(DIRS):
            nx, ny = head[0] + dx, head[1] + dy
            if not (0 <= nx < env.size and 0 <= ny < env.size):
                fatal[a] = True
                continue
            occ = set(env.body[:-1]) if len(env.body) > 1 else set()
            fatal[a] = (nx, ny) in occ or (env.poison is not None and (nx, ny) == env.poison)
        a_chosen = int(np.argmax(ag.q_values(obs)))
        if a_chosen == (env.dir + 2) % 4:
            a_chosen = env.dir
        safe = [a for a in range(4) if not fatal[a] and a != (env.dir + 2) % 4]

        obs, _r, done, info = env.step(int(np.argmax(ag.q_values(prev_obs))))
        if done and info.get("death") == "self":
            deaths += 1
            safe_counts.append(len(safe))
            if len(safe) > 0:
                had_safe += 1
            # 观测里把致命方向标成危险了吗 (直/右/左 = 0,1,2)
            rel = [prev_dir, (prev_dir + 1) % 4, (prev_dir - 1) % 4]
            idx = rel.index(a_chosen) if a_chosen in rel else None
            if idx is not None and prev_obs[idx] > 0.5:
                seen_flagged += 1

print(f"自杀局 {deaths} 次")
print(f"- 死亡那一步仍有安全动作: {had_safe}/{deaths} ({had_safe/max(1,deaths):.0%})")
print(f"- 可选安全动作数分布: {np.bincount(safe_counts, minlength=4).tolist()} (索引=安全动作个数, 值=局数)")
print(f"- 观测里已把致命方向标为危险、它照样撞: {seen_flagged}/{deaths} ({seen_flagged/max(1,deaths):.0%})")
