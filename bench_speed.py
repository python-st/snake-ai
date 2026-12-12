import time, numpy as np, torch
from env import SnakeEnv
from agent import DQNAgent

def timeit(fn, n, warm=2):
    for _ in range(warm):
        fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n

def build(c1=16, c2=64, c3=32, fc=256, gru=256, batch=64):
    env = SnakeEnv(obs_mode="grid", seed=0)
    ag = DQNAgent(env.obs_shape, policy="cnn_gru", backend="torch", device="cpu",
                  cnn_c1=c1, cnn_c2=c2, cnn_c3=c3, cnn_fc=fc, cnn_gru_hidden=gru,
                  batch_size=batch, buffer_size=2000, target_sync=500)
    return env, ag

print("torch threads =", torch.get_num_threads(), "| interop =", torch.get_num_interop_threads())
env, ag = build()
obs = env.reset(seed=0)
# 填池子
for i in range(400):
    a = ag.act(obs, 0.5)
    o2, r, d, info = env.step(a)
    ag.observe(obs, a, r, o2, d and not info["truncated"], episode_end=d)
    obs = o2 if not d else env.reset(seed=i + 1)
print("buffer", len(ag.buffer))

t_env = timeit(lambda: env.step(0), 500)
x = np.ascontiguousarray(obs[None])
h = ag.online.zero_hidden(1)
t_fwd1 = timeit(lambda: ag.online.forward_h(x, h), 200)
t_act = timeit(lambda: ag.act(obs, 0.0), 100)
t_train = timeit(lambda: ag.train_step(), 40)
print(f"env.step      {t_env*1000:7.2f} ms")
print(f"forward(1)    {t_fwd1*1000:7.2f} ms")
print(f"act(含前向)   {t_act*1000:7.2f} ms")
print(f"train_step(64){t_train*1000:7.2f} ms   <- 每步一次时的主成本")

for te in (1, 2, 4, 8):
    per = t_act + t_env + t_train / te
    print(f"  train_every={te}: {1/per:6.1f} 步/秒 (每步 {per*1000:6.1f} ms)")

print("--- 线程数对 train_step 的影响 ---")
for n in (1, 2, 4, 8):
    torch.set_num_threads(n)
    print(f"  threads={n}: {timeit(lambda: ag.train_step(), 20)*1000:7.2f} ms")
torch.set_num_threads(8)

print("--- bf16 autocast ---")
try:
    s = ag.buffer.sample(64)
    h0, h1 = s[6], s[7]
    def one_bf16():
        with torch.autocast("cpu", dtype=torch.bfloat16):
            ag.online.train_batch(s[0], s[1], np.zeros(64, "float32"), h0)
    print(f"  train_batch bf16: {timeit(one_bf16, 15)*1000:7.2f} ms")
except Exception as exc:
    print("  bf16 不可用:", exc)
print(f"  train_batch fp32: {timeit(lambda: ag.online.train_batch(s[0], s[1], np.zeros(64,'float32'), h0), 15)*1000:7.2f} ms")

print("--- 小一点的网络 ---")
for cfg in ((8, 32, 16, 128, 128), (8, 16, 16, 64, 128)):
    e2, a2 = build(*cfg)
    st = a2.buffer
    for i in range(200):
        st.push(np.zeros(e2.obs_shape, "float32"), 0, 0.0, np.zeros(e2.obs_shape, "float32"), 0.0, 0.6,
                np.zeros((1, cfg[4]), "float32"), np.zeros((1, cfg[4]), "float32"))
    s2b = a2.buffer.sample(64)
    tt = timeit(lambda: a2.online.train_batch(s2b[0], s2b[1], np.zeros(64, "float32"), s2b[6]), 15)
    print(f"  c={cfg[:3]} fc={cfg[3]} gru={cfg[4]}: train {tt*1000:6.2f} ms, 参数 {sum(p.numel() for p in a2.online.model.parameters()):,}")
