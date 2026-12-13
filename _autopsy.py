"""解剖训练好的策略: 跑很多局, 看分数分布和死法。"""
import numpy as np
from agent import DQNAgent
from env import OBS_DIM, N_ACTIONS, SnakeEnv

ag = DQNAgent(obs_dim=OBS_DIM, n_actions=N_ACTIONS, seed=0)
ag.load("runs/dqn/best.npz")
env = SnakeEnv(seed=900)
# 分数分布比均值更能说明问题: 均值 25 但 p90 是 42, 说明它"有能力但发挥不稳定",
# 这和"完全学不会"是两种不同的病, 修法也不同。

scores, deaths, lens, steps = [], [], [], []
for k in range(60):
    obs = env.reset(seed=900 + k)
    done = False
    t = 0
    info = {"score": 0}
    while not done:
        obs, _r, done, info = env.step(int(np.argmax(ag.q_values(obs))))
        t += 1
    scores.append(info["score"]); deaths.append(info.get("death") or "trunc")
    lens.append(info["length"]); steps.append(t)
s = np.array(scores)
print(f"分数: 平均 {s.mean():.1f} 中位数 {np.median(s):.0f} 最高 {s.max()} 最低 {s.min()} 标准差 {s.std():.1f}")
print(f"分位: p10 {np.percentile(s,10):.0f} p50 {np.percentile(s,50):.0f} p90 {np.percentile(s,90):.0f}")
# 次数 + 占比一起打: 只看次数不知道"是普遍还是偶发", 只看占比不知道样本量
print("死因:", {d: f"{deaths.count(d)} 次 {deaths.count(d) / len(deaths):.0%}"
                for d in set(deaths)})
print(f"死亡时身体长度: 平均 {np.mean(lens):.1f}; 步数: 平均 {np.mean(steps):.0f}")
