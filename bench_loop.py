"""真实循环基准: act + env.step + observe + 每 te 步一次 train_step, 池子预先填满。"""
import time, numpy as np
from env import SnakeEnv
from agent import DQNAgent

env = SnakeEnv(obs_mode="grid", seed=0)

def run(batch, threads, te, n=80):
    ag = DQNAgent(env.obs_shape, policy="cnn_gru", backend="torch", device="cpu",
                  cnn_c1=16, cnn_c2=64, cnn_c3=32, cnn_fc=256, cnn_gru_hidden=256,
                  batch_size=batch, buffer_size=5000, threads=threads)
    obs = env.reset(seed=0)
    h = ag.online.zero_hidden(1)[0]
    for _ in range(batch * 4):
        ag.buffer.push(obs, 0, 0.1, obs, 0.0, 0.99, h, h)
    for _ in range(8):
        ag.act(obs, 0.05); ag.train_step()
    t0 = time.perf_counter()
    for i in range(n):
        a = ag.act(obs, 0.05)
        nobs, r, done, info = env.step(a)
        ag.observe(obs, a, r, nobs, float(done and not info["truncated"]), episode_end=done)
        if i % te == 0:
            ag.train_step()
        obs = nobs if not done else env.reset()
    per = (time.perf_counter() - t0) / n
    return per, 1.0 / per

print(f"{'配置':30s} {'每步':>8s} {'步/秒':>7s} {'15万步耗时':>10s}")
for label, batch, threads, te in [
    ("batch64 te4 th1", 64, 1, 4),
    ("batch64 te4 th2", 64, 2, 4),
    ("batch64 te4 th4", 64, 4, 4),
    ("batch64 te4 th8 (原配置)", 64, 8, 4),
    ("batch64 te8 th2", 64, 2, 8),
    ("batch96 te4 th2", 96, 2, 4),
]:
    per, sps = run(batch, threads, te)
    mins = 150000 / sps / 60
    print(f"{label:30s} {per*1000:6.1f}ms {sps:7.1f} {mins:8.0f} 分")
