"""稳态吞吐基准: 先把回放池填满, 再计时, 避开"池子没满所以没在训练"的假象。"""
import time, numpy as np, torch
from env import SnakeEnv
from agent import DQNAgent

env = SnakeEnv(obs_mode="grid", seed=0)
obs = env.reset(seed=0)

def build(batch, gru, fc, threads):
    ag = DQNAgent(env.obs_shape, policy="cnn_gru", backend="torch", device="cpu",
                  cnn_c1=16, cnn_c2=64, cnn_c3=32, cnn_fc=fc, cnn_gru_hidden=gru,
                  batch_size=batch, buffer_size=5000, threads=threads)
    h = ag.online.zero_hidden(1)[0]
    for _ in range(batch * 4):          # 池子填够, 保证 train_step 立即生效
        ag.buffer.push(obs, 0, 0.1, obs, 0.0, 0.99, h, h)
    return ag

def measure(batch, gru, fc, threads, te, n=60):
    ag = build(batch, gru, fc, threads)
    h = ag.online.zero_hidden(1)
    for _ in range(10):                 # 预热: 让 torch 线程池起来
        ag.act(obs, 0.05); ag.train_step()
    t0 = time.perf_counter()
    for i in range(n):
        ag.act(obs, 0.05)
        if i % te == 0:
            ag.train_step()
    per = (time.perf_counter() - t0) / n
    return per, 1.0 / per

print(f"{'配置':38s} {'每步耗时':>10s} {'步/秒':>8s}")
for label, batch, gru, fc, threads, te in [
    ("batch64  gru256 fc256  th8 te4 (原)", 64, 256, 256, 8, 4),
    ("batch64  gru256 fc256  th8 te1", 64, 256, 256, 8, 1),
    ("batch128 gru256 fc256  th8 te4", 128, 256, 256, 8, 4),
    ("batch128 gru256 fc256  th8 te8", 128, 256, 256, 8, 8),
    ("batch256 gru256 fc256  th8 te4", 256, 256, 256, 8, 4),
    ("batch128 gru128 fc128  th8 te4", 128, 128, 128, 8, 4),
]:
    per, sps = measure(batch, gru, fc, threads, te)
    print(f"{label:38s} {per*1000:9.1f}ms {sps:8.1f}")
print("\n线程数影响 (batch128 gru256 fc256 te4):")
for th in (1, 2, 4, 8):
    per, sps = measure(128, 256, 256, th, 4)
    print(f"  threads={th}: {per*1000:6.1f}ms -> {sps:5.1f} 步/秒")
