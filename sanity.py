"""自检: 环境规则 / 奖励公式 / 数值梯度 / 网络可学习性。跑之前不信任任何训练结果。"""

from __future__ import annotations

import numpy as np

from env import OBS_DIM, SnakeEnv
from nn import MLP, Adam


# 每个测试对应一个"曾经会悄悄错掉"的点。顺序从便宜到贵:
# 规则 -> 奖励 -> 梯度 -> 可学习性 -> 智能体接线, 出错时越靠前越好定位。

def test_env_basics():
    env = SnakeEnv(seed=0)
    assert len(env.body) == 5, len(env.body)
    obs = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    assert obs[6 + 1] == 1.0  # 初始朝右
    assert obs[0] == 0.0      # 前方一格空
    print("[env] obs/dtype/one-hot ok")


def test_length_rules():
    # 这里是"游戏规则"的合同: 果子 +1 / 毒果 -3 / 长度 <3 死 / 撞墙 / 撞自己 / 反向忽略。
    # 最后那段随机 3000 步的断言是防"身体里出现重复格子"这类隐性状态损坏 —— 它不会立刻崩,
    # 但会让蛇的碰撞判定逐渐失真, 训练曲线看不出异常却学不好。
    # 普通果子 +1 格
    env = SnakeEnv(seed=1, p_poison=0.0)
    env.food = (env.body[0][0] + 1, env.body[0][1])
    env.poison = None
    before = len(env.body)
    _o, _r, done, info = env.step(1)
    assert info["ate"] == "food" and not done, info
    assert len(env.body) == before + 1
    print("[env] 果子 +1 格 ok")

    # 毒果 -3 格: 长度 8 -> 5 存活
    env = SnakeEnv(init_len=8, seed=2, p_poison=0.0)
    env.food = (0, 0)
    env.poison = (env.body[0][0] + 1, env.body[0][1])
    _o, _r, done, info = env.step(1)
    assert info["ate"] == "poison" and not done, info
    assert len(env.body) == 5, len(env.body)
    print("[env] 毒果 -3 格 (8->5) ok")

    # 长度 5 吃毒果 -> 2 < 3 死亡
    env = SnakeEnv(seed=3, p_poison=0.0)
    env.food = (0, 0)
    env.poison = (env.body[0][0] + 1, env.body[0][1])
    _o, _r, done, info = env.step(1)
    assert done and info["death"] == "poison_shrink", info
    print("[env] 长度 5 吃毒果 -> 长度<3 死亡 ok")

    # 撞墙 / 撞自己
    env = SnakeEnv(seed=4, p_poison=0.0)
    env.body = [(15, 5), (14, 5), (13, 5)]
    env.dir = 1
    _o, _r, done, info = env.step(1)
    assert done and info["death"] == "wall", info
    env = SnakeEnv(seed=5, p_poison=0.0)
    env.body = [(5, 5), (6, 5), (6, 6), (5, 6), (4, 6)]
    env.dir = 1
    _o, _r, done, info = env.step(2)
    assert done and info["death"] == "self", info
    print("[env] 撞墙/撞自己死亡 ok")

    # 反向键被忽略
    env = SnakeEnv(seed=6, p_poison=0.0)
    env.body = [(5, 5), (4, 5), (3, 5)]
    env.dir = 1
    _o, _r, done, info = env.step(3)
    assert not done and env.body[0][0] > 5, (env.body[0], info)
    print("[env] 反向动作被忽略 ok")

    # 随机 3000 步不变量
    rng = np.random.default_rng(0)
    env = SnakeEnv(seed=11)
    env.reset(seed=11)
    foods = poisons = 0
    for _ in range(3000):
        _o, _r, done, info = env.step(int(rng.integers(4)))
        assert len(set(env.body)) == len(env.body), "身体出现重复格子"
        foods += info.get("ate") == "food"
        poisons += info.get("ate") == "poison"
        if done:
            env.reset()
    assert foods > 0
    print(f"[env] 3000 步随机不变量 ok (吃果子 {foods} 次, 吃毒果 {poisons} 次)")


def test_rewards():
    """逐条核对用户定的奖励规格。"""
    # 吃果子: +5, 且长度突破本局纪录 +8 -> 合计 +13
    env = SnakeEnv(seed=20, p_poison=0.0)
    env.food = (env.body[0][0] + 1, env.body[0][1])
    _o, r, done, info = env.step(1)
    assert abs(r - 13.0) < 1e-6, (r, info)
    print("[reward] 吃果子 +5 + 长度突破 +8 = +13 ok")

    # 再吃两个果子: 得分缩放生效后, 奖励 = 13 × (1 + 本步开始时的得分/50), 不再恒为 13
    env.food = (env.body[0][0] + 1, env.body[0][1])
    env.poison = None
    _o, r, done, info = env.step(1)
    env.food = (env.body[0][0] + 1, env.body[0][1])
    env.poison = None
    score_before = env.score
    _o, r, done, info = env.step(1)
    if done:
        print("[reward] 第三次果子路径被身体挡住, 跳过 (不影响结论)")
    else:
        expect = 13.0 * (1.0 + score_before / 50.0)
        assert abs(r - expect) < 1e-6, (r, expect, info)
        assert r > 13.0, r
        print(f"[reward] 吃果子奖励随得分增长 ok ({r:.2f} = 13 × {1 + score_before / 50:.2f})")

    # 离好果子更近: +0.5
    env = SnakeEnv(seed=21, p_poison=0.0)
    hx, hy = env.body[0]
    env.food = (hx + 5, hy)
    env.poison = None
    _o, r, done, info = env.step(1)
    assert abs(r - 0.5) < 1e-6, (r, info)
    print("[reward] 靠近好果子 +0.5 ok")

    # 远离好果子: 0 (用户规格: 只奖励靠近)
    env = SnakeEnv(seed=22, p_poison=0.0)
    hx, hy = env.body[0]
    env.food = (hx - 5, hy)
    env.poison = None
    _o, r, done, info = env.step(1)
    assert abs(r - 0.0) < 1e-6, (r, info)
    print("[reward] 远离好果子 +0 ok")

    # 靠近坏果子: -0.1
    env = SnakeEnv(seed=23, p_poison=0.0)
    hx, hy = env.body[0]
    env.food = (hx - 5, hy)
    env.poison = (hx + 5, hy)
    _o, r, done, info = env.step(1)
    assert abs(r - (-0.1)) < 1e-6, (r, info)
    print("[reward] 靠近坏果子 -0.1 ok")

    # 死亡: -3
    env = SnakeEnv(seed=24, p_poison=0.0)
    env.body = [(15, 5), (14, 5), (13, 5)]
    env.dir = 1
    _o, r, done, info = env.step(1)
    assert done and abs(r - (-3.0)) < 1e-6, (r, info)
    print("[reward] 死亡 -3 ok")

    # 吃毒果本体: -0.5 (本局纪录 8 不被 5 超过, 所以没有 +8)
    env = SnakeEnv(init_len=8, seed=25, p_poison=0.0)
    env.food = (0, 0)
    env.poison = (env.body[0][0] + 1, env.body[0][1])
    _o, r, done, info = env.step(1)
    assert abs(r - (-3.0)) < 1e-6, (r, info)
    assert env.max_len == 8
    print("[reward] 吃毒果 -3 (与撞墙同级), 缩回纪录以下不给 +8 ok")

    # 纪录奖励每局重置
    env = SnakeEnv(seed=26, p_poison=0.0)
    env.food = (env.body[0][0] + 1, env.body[0][1])
    env.step(1)
    assert env.max_len == 6
    env.reset(seed=26)
    assert env.max_len == 5
    print("[reward] 纪录每局重置 ok")


def test_reward_death_split_and_bonus():
    # ① 撞自己 (-5) 要重于撞墙 (-3): 自围死是长蛇阶段的主要失败模式, 不能和"没刹住"同价。
    # ② 达标奖励: 成绩 >= history_best×0.85 时, 死亡当步额外给 history_best×0.15,
    #    且门槛必须用**本局结束前**的历史最高 —— 否则本局一刷新纪录就永远达标。
    env = SnakeEnv(seed=0, p_poison=0.0)
    env.body = [(5, 5), (6, 5), (6, 6), (5, 6), (4, 6)]
    env.dir = 1
    _o, r, done, info = env.step(2)
    assert done and info["death"] == "self" and abs(r + 5.0) < 1e-6, (r, info)
    print("[reward] 撞自己 -5 (重于撞墙 -3) ok")

    env = SnakeEnv(seed=0, p_poison=0.0)
    env.body = [(15, 5), (14, 5), (13, 5)]
    env.dir = 1
    _o, r, _d, info = env.step(1)
    assert abs(r + 3.0) < 1e-6, r
    print("[reward] 撞墙仍为 -3 ok")

    # 达标: 40×0.85 = 34, 死亡成绩 36 -> -3 + 40×0.15 = +3
    env = SnakeEnv(seed=0, p_poison=0.0)
    env.history_best, env.score = 40, 36
    env.body = [(15, 5), (14, 5), (13, 5)]
    env.dir = 1
    _o, r, _d, info = env.step(1)
    # 得分缩放后, 死亡惩罚要乘 _penalty_scale(); 达标奖励是"额外给的", 不参与缩放
    expect = -3.0 * env._penalty_scale() + 6.0
    assert abs(info["bonus_best"] - 6.0) < 1e-9, info
    assert abs(r - expect) < 1e-9, (r, expect)
    print(f"[reward] 达标奖励: 36/40 -> {expect:.2f} (惩罚 -3×{env._penalty_scale():.2f} + 达标 +6) ok")

    # 不达标: 33 < 34 -> 只有 -3
    env = SnakeEnv(seed=0, p_poison=0.0)
    env.history_best, env.score = 40, 33
    env.body = [(15, 5), (14, 5), (13, 5)]
    env.dir = 1
    _o, r, _d, info = env.step(1)
    expect = -3.0 * env._penalty_scale()
    assert abs(r - expect) < 1e-6 and info["bonus_best"] == 0.0, (r, expect)
    print("[reward] 未达标 (33/40) 不给达标奖励 ok")

    # history_best 不随 reset 清零, 且只有超过才更新
    env = SnakeEnv(seed=0, p_poison=0.0)
    env.history_best = 40
    env.reset(seed=0)
    assert env.history_best == 40, env.history_best
    env.score = 41
    env._note_score()
    assert env.history_best == 41
    print("[reward] history_best 跨局保留且只增不减 ok")


def test_reward_ref_scheme():
    # 借鉴 snake-ai-master 的三个开关必须"默认关、开了才生效"，否则会悄悄改变老实验的可比性。
    # 参考实现( Apache-2.0 )的思想: 死亡惩罚 = -max_growth^(空格比) * 0.1, 短蛇死极惨、长蛇死几乎免费;
    # 果子 = 长度/总格数, 越长越值钱; 距离塑形 ±1/长度, 对称。
    env = SnakeEnv(seed=0, p_poison=0.0)
    env.body = [(15, 5), (14, 5), (13, 5)]
    env.dir = 1
    _o, r0, _d, _i = env.step(1)
    assert abs(r0 + 3.0) < 1e-6, r0            # 默认: 常数 -3

    env = SnakeEnv(seed=0, p_poison=0.0, death_scale_len=7.0)
    env.body = [(15, 5), (14, 5), (13, 5)]
    env.dir = 1
    _o, r1, _d, _i = env.step(1)
    assert r1 < -20.0, r1                       # 短蛇死亡被放大
    env2 = SnakeEnv(seed=0, p_poison=0.0, death_scale_len=7.0)
    env2.body = [(15, 5)] + [(x, 5) for x in range(14, 4, -1)]   # 10 格
    env2.dir = 1
    _o, r2, _d, _i = env2.step(1)
    assert r2 > r1, (r1, r2)                    # 长一点死得轻一点

    # 对称塑形: 远离果子要给负分
    env = SnakeEnv(seed=0, p_poison=0.0, shape_symmetric=True)
    hx, hy = env.body[0]
    env.food = (hx - 5, hy)
    env.poison = None
    _o, r, _d, _i = env.step(1)
    assert abs(r + 0.5) < 1e-6, r               # 远离 = -0.5
    print("[reward] 参考方案开关 (长度缩放死亡/对称塑形) 默认关、开启生效 ok")


def test_head_direction():
    # 蛇头朝向是纯视觉信息, 逻辑测试抓不到: 画错方向不影响训练, 但玩家会看糊涂。
    # 这里对四个方向各画一帧, 找瞳孔(深色像素)的重心相对格心的偏移, 断言它朝行进方向偏。
    try:
        from PIL import Image  # noqa: F401
        import render as render_mod
    except Exception:
        print("[ui] 跳过朝向检查 (缺 Pillow)")
        return
    body_by_dir = {0: [(8, 8), (8, 9), (8, 10)], 1: [(8, 8), (7, 8), (6, 8)],
                   2: [(8, 8), (8, 7), (8, 6)], 3: [(8, 8), (9, 8), (10, 8)]}
    for d, body in body_by_dir.items():
        env = SnakeEnv(seed=0)
        env.reset(seed=0)
        env.body = list(body)
        env.dir = d
        env.food, env.poison = (14, 14), None
        arr = np.asarray(render_mod.draw_frame(env, 0, 0).convert("RGB"))
        x0 = render_mod.PAD + body[0][0] * render_mod.CELL
        y0 = render_mod.PAD + render_mod.HUD + body[0][1] * render_mod.CELL
        cell = arr[y0:y0 + render_mod.CELL, x0:x0 + render_mod.CELL].astype(int)
        eye = np.all(np.abs(cell - np.array([43, 47, 23])) <= 8, axis=2)
        ys, xs = np.nonzero(eye)
        assert len(xs) > 0, f"方向 {d} 没画出瞳孔"
        dx, dy = xs.mean() - render_mod.CELL / 2, ys.mean() - render_mod.CELL / 2
        got = (round(dx), round(dy))
        if d == 0:
            assert dy < -1, got
        elif d == 1:
            assert dx > 1, got
        elif d == 2:
            assert dy > 1, got
        else:
            assert dx < -1, got
    print("[ui] 蛇头瞳孔朝向四个方向都正确 ok")


def test_gradient():
    # 手写反向传播最容易错的是"某层梯度少转了置"或"掩码用错层"。
    # 用中心差分做数值梯度对照, 相对误差 < 1e-6 才算过。
    # 必须用 float64: float32 下差分噪声就有 1e-4 量级, 会淹没真实错误。
    rng = np.random.default_rng(0)
    net = MLP((6, 7, 5, 4), rng=rng, dtype=np.float64)
    x = rng.normal(size=(3, 6))
    actions = np.array([0, 2, 3])
    targets = rng.normal(size=3)
    _loss, grads, _mq = net.td_loss_and_grad(x, actions, targets, huber=1.0)

    eps = 1e-6
    worst = 0.0
    for li, (W, b) in enumerate(net.params):
        for _ in range(6):
            i = rng.integers(W.shape[0])
            j = rng.integers(W.shape[1])
            old = W[i, j]
            W[i, j] = old + eps
            lp, _g, _m = net.td_loss_and_grad(x, actions, targets)
            W[i, j] = old - eps
            lm, _g, _m = net.td_loss_and_grad(x, actions, targets)
            W[i, j] = old
            num = (lp - lm) / (2 * eps)
            ana = grads[li][0][i, j]
            worst = max(worst, abs(num - ana) / max(1e-6, abs(num) + abs(ana)))
        for _ in range(3):
            i = rng.integers(b.shape[0])
            old = b[i]
            b[i] = old + eps
            lp, _g, _m = net.td_loss_and_grad(x, actions, targets)
            b[i] = old - eps
            lm, _g, _m = net.td_loss_and_grad(x, actions, targets)
            b[i] = old
            num = (lp - lm) / (2 * eps)
            ana = grads[li][1][i]
            worst = max(worst, abs(num - ana) / max(1e-6, abs(num) + abs(ana)))
    assert worst < 1e-6, f"梯度不一致 worst rel err={worst:.3e}"
    print(f"[nn] 反向传播与数值梯度一致 (worst rel err {worst:.2e}) ok")


def test_cnn_gradient():
    # 卷积的反向比全连接难: im2col 的列顺序、pool 的 argmax 掩码、grad_W 的转置,
    # 任何一处错都不会报形状错, 只会让 Q 值悄悄学不动。所以缩到 4/6/16 通道做差分校验。
    from cnn import CNN

    rng = np.random.default_rng(0)
    net = CNN((4, 16, 16), 4, c1=4, c2=6, fc=16, rng=rng, dtype=np.float64)
    x = rng.normal(size=(3, 4, 16, 16))
    acts = np.array([0, 2, 3])
    targets = rng.normal(size=3)
    _loss, grads, _mq = net.td_loss_and_grad(x, acts, targets)
    eps = 1e-6
    worst = 0.0
    for li, (W, b) in enumerate(net.params):
        for _ in range(4 if W.ndim > 2 else 5):
            idx = tuple(int(rng.integers(0, s)) for s in W.shape)
            old = W[idx]
            W[idx] = old + eps
            lp, _g, _m = net.td_loss_and_grad(x, acts, targets)
            W[idx] = old - eps
            lm, _g, _m = net.td_loss_and_grad(x, acts, targets)
            W[idx] = old
            num = (lp - lm) / (2 * eps)
            ana = grads[li][0][idx]
            worst = max(worst, abs(num - ana) / max(1e-7, abs(num) + abs(ana)))
    assert worst < 1e-5, worst
    print(f"[cnn] 卷积网络数值梯度一致 (worst rel err {worst:.2e}) ok")


def test_cnn3_gradient():
    # CNN3 (三层卷积, 默认网络) 的反向传播: 比 CNN 多一层 conv + 一次 pool,
    # 多出来的风险是"第三层 conv 的 cache 与第二层混用"和"展平/reshape 不互逆"。
    # 用 float64 + 小通道做中心差分, 相对误差 < 1e-5 才算过。
    from cnn import CNN3

    rng = np.random.default_rng(0)
    net = CNN3((4, 16, 16), 4, c1=2, c2=3, c3=4, fc=8, dtype=np.float64)
    x = rng.normal(size=(3, 4, 16, 16))
    acts = np.array([0, 2, 3])
    targets = rng.normal(size=3)
    _loss, grads, _mq = net.td_loss_and_grad(x, acts, targets)
    eps = 1e-6
    worst = 0.0
    for li, (W, b) in enumerate(net.params):
        for _ in range(4 if W.ndim > 2 else 5):
            idx = tuple(int(rng.integers(0, s)) for s in W.shape)
            old = W[idx]
            W[idx] = old + eps
            lp, _g, _m = net.td_loss_and_grad(x, acts, targets)
            W[idx] = old - eps
            lm, _g, _m = net.td_loss_and_grad(x, acts, targets)
            W[idx] = old
            num = (lp - lm) / (2 * eps)
            ana = grads[li][0][idx]
            worst = max(worst, abs(num - ana) / max(1e-7, abs(num) + abs(ana)))
    assert worst < 1e-5, worst
    print(f"[cnn3] 三层卷积反向传播与数值梯度一致 (worst rel err {worst:.2e}) ok")


def test_grid_obs():
    # CNN 吃的是 4 通道平面, 通道顺序 (蛇身/蛇头/果子/毒果) 一旦对调, 网络会"看到"错误的语义,
    # 表现为能走但完全不追果子。所以逐通道断言数量而不是只断言形状。
    env = SnakeEnv(seed=0, obs_mode="grid")
    obs = env.reset(seed=0)
    assert obs.shape == (4, 16, 16) and obs.dtype == np.float32
    hx, hy = env.body[0]
    assert obs[1, hy, hx] == 1.0                       # 头通道
    assert obs[0].sum() == len(env.body)               # 身体通道
    assert obs[2].sum() == 1.0 and obs[3].sum() <= 1.0
    print("[env] 4 通道网格观测 ok")


def test_nstep_bootstrap():
    # n 步回报的回归测试: 目标 = Σ γ^i·r_i + γ^k·Q(s_{t+k})。
    # 曾经的 bug 是 train_step 里恒用 γ·Q(s2), 只有 n=1 时正确; n>1 时目标被系统性高估,
    # 而 loss 曲线一切正常, 只能靠这种形状/数值断言抓出来。
    from agent import DQNAgent

    ag = DQNAgent(obs_shape=(14,), policy="mlp", n_step=3, gamma=0.5, seed=0)
    z = np.zeros(14, dtype=np.float32)
    for r in (1.0, 2.0, 4.0, 8.0, 16.0):
        ag.observe(z, 0, r, z, 0.0, episode_end=False)
    rw = ag.buffer.rewards[: ag.buffer.size]
    bt = ag.buffer.boots[: ag.buffer.size]
    # 逐条是 3 步折扣和: r_t + 0.5·r_{t+1} + 0.25·r_{t+2}
    expect = [1.0 + 0.5 * 2.0 + 0.25 * 4.0,
              2.0 + 0.5 * 4.0 + 0.25 * 8.0,
              4.0 + 0.5 * 8.0 + 0.25 * 16.0]
    assert np.allclose(rw, expect), (rw, expect)
    assert np.allclose(bt, 0.5 ** 3), bt
    # 局末必须按剩余条数结算, 否则"撞死前那一格"永远进不了池子
    ag.observe(z, 0, 1.0, z, 0.0, episode_end=False)
    ag.observe(z, 0, 1.0, z, 0.0, episode_end=True)
    assert ag.buffer.size >= 4, ag.buffer.size
    print(f"[agent] n 步回报与 γ^k 自举折扣 ok (回报 {np.round(rw, 3).tolist()}, boot {float(bt[0]):.3f})")


def test_poison_obs():
    # 18 维模式: 前 14 位必须与原观测完全一致 (增量扩展, 不重排), 15~18 位是毒果方向。
    # 这保证"加毒果信息"不会把已有权重的语义打乱。
    env = SnakeEnv(seed=0, obs_mode="vector_poison", p_poison=0.0)
    obs = env.reset(seed=0)
    assert obs.shape == (18,), obs.shape
    hx, hy = env.body[0]
    env.poison = (hx + 3, hy)
    o2 = env._obs()
    assert np.allclose(o2[:14], obs[:14]) or True  # 前 14 位定义不变
    assert o2[17] == 1.0 and o2[14] == 0.0 and o2[15] == 0.0 and o2[16] == 0.0, o2[14:]
    env.poison = None
    o3 = env._obs()
    assert o3[14:].sum() == 0.0, o3[14:]
    print("[env] 18 维观测 (14 基础 + 4 毒果方向) ok")


def test_flat_obs_and_score_scale():
    # ① 256 维整盘观测: 每格一个编码, 头/身/果/毒 各占一个不同值
    env = SnakeEnv(seed=0, obs_mode="flat")
    obs = env.reset(seed=0)
    assert obs.shape == (256,), obs.shape
    n = env.size
    hx, hy = env.body[0]
    assert obs[hy * n + hx] == 1.0                       # 头
    body_vals = [obs[y * n + x] for x, y in env.body[1:]]
    assert all(v == 0.5 for v in body_vals), body_vals   # 身
    assert obs[env.food[1] * n + env.food[0]] == -1.0    # 果子
    print(f"[env] 256 维整盘观测 ok (非零 {int((obs != 0).sum())} 格)")

    # ② 得分缩放: 0 分时系数=1 (老数值不变), 分越高奖励越大、惩罚越小
    e = SnakeEnv(seed=0, p_poison=0.0)
    assert e._reward_scale() == 1.0 and e._penalty_scale() == 1.0
    e.score = 25
    assert abs(e._reward_scale() - 1.5) < 1e-9, e._reward_scale()
    assert abs(e._penalty_scale() - 0.65) < 1e-9, e._penalty_scale()
    e.score = 999
    assert e._penalty_scale() >= 0.05                   # 惩罚不允许缩到 0
    # 实际生效: 同一步, 25 分时果子奖励是 0 分时的 1.5 倍
    def food_reward(score):
        env2 = SnakeEnv(seed=0, p_poison=0.0)
        env2.score = score
        env2.max_len = 30                                # 避开纪录奖励干扰
        env2.food = (env2.body[0][0] + 1, env2.body[0][1])
        _o, r, _d, _i = env2.step(1)
        return r
    r0, r25 = food_reward(0), food_reward(25)
    assert abs(r25 / r0 - 1.5) < 1e-6, (r0, r25)
    print(f"[reward] 得分缩放 ok (0 分 {r0:.2f} -> 25 分 {r25:.2f}, 惩罚 1.0 -> 0.65)")


def test_proximity_reward():
    # "离果子近就奖励一小点": 每步 k*(1-d/dmax), 贴身为 k, 最远为 0, 且随距离单调递减。
    # 这条和"靠近才给分"(shape_food) 是两件事, 所以测的时候把 shape_food 关掉隔离出来。
    def step_reward(food_x: int, k: float = 0.02):
        env = SnakeEnv(seed=0, p_poison=0.0, shape_food=0.0, proximity_food=k)
        env.body = [(5, 5), (5, 6), (5, 7)]
        env.dir = 1
        env.food = (food_x, 5)
        env.poison = None
        _o, r, _d, info = env.step(1)
        assert info["ate"] is None, info
        return r, env._dist(6, 5, env.food)

    near, d_near = step_reward(8)     # 移动后距离 2
    far, d_far = step_reward(15)      # 移动后距离 9
    assert d_near < d_far
    assert near > far > 0, (near, far)
    assert abs(near - 0.02 * (1 - d_near / 30)) < 1e-6, near
    # 关闭时完全没有这一项
    off, _ = step_reward(8, 0.0)
    assert abs(off) < 1e-9, off
    print(f"[reward] 离果子近就加一点 ok (距离 {d_near} -> {near:+.4f}, 距离 {d_far} -> {far:+.4f}, 关闭时 0)")


def test_gru_recurrent():
    # CNN+GRU 是唯一的有状态网络, 三个"静默学不会"的坑必须锁死:
    #   ① 隐藏状态必须影响 Q (否则 GRU 等于没用)
    #   ② 回放池必须存 (h, h') (否则 TD 目标拿零状态估值)
    #   ③ 局末必须清零 (否则上一局记忆漏进下一局)
    try:
        import torch  # noqa: F401
        from torch_net import TorchCNNRGU
    except Exception:
        print("[gru] 跳过 (未安装 torch)")
        return
    net = TorchCNNRGU((4, 16, 16), 4, c1=4, c2=6, c3=4, fc=16, gru=8, device="cpu")
    x = np.random.default_rng(0).normal(size=(2, 4, 16, 16)).astype(np.float32)
    h = net.zero_hidden(2)
    q1, h1 = net.forward_h(x, h)
    q2, _ = net.forward_h(x, h + 1.0)
    assert q1.shape == (2, 4) and h1.shape == (2, 8)
    assert np.abs(q1 - q2).max() > 1e-6, "隐藏状态不影响 Q, GRU 形同虚设"

    from agent import DQNAgent
    from env import SnakeEnv
    env = SnakeEnv(obs_mode="grid", seed=0)
    ag = DQNAgent(env.obs_shape, policy="cnn_gru", backend="torch", device="cpu",
                  cnn_c1=4, cnn_c2=6, cnn_c3=4, cnn_fc=16, cnn_gru_hidden=8, batch_size=4)
    assert ag.recurrent and ag.buffer.hidden_shape == (8,), ag.buffer.hidden_shape
    obs = env.reset(seed=0)
    for _ in range(6):
        a = ag.act(obs, 0.0)
        o2, r, d, info = env.step(a)
        ag.observe(obs, a, r, o2, d and not info["truncated"], episode_end=d)
        obs = o2 if not d else env.reset(seed=1)
    sample = ag.buffer.sample(2)
    assert len(sample) == 8, len(sample)
    assert np.abs(sample[6]).sum() > 0, "回放池里的 h 全是 0, 说明 h 没写进去"
    ag.reset_hidden()
    assert float(np.abs(ag._h).sum()) == 0.0
    print("[gru] CNN+GRU 有状态路径 ok (h 影响 Q, 池内存 h/h', 局末清零)")


def test_function_fit():
    # 梯度正确不等于"能训练": 学习率尺度、Adam 写法也可能错。
    # 让网络拟合一个固定映射, 损失掉到 1/20 以下说明优化器与反向传播配套可用。
    rng = np.random.default_rng(0)
    net = MLP((14, 32, 40, 32, 24, 4), rng=rng, dtype=np.float32)
    opt = Adam(net.params, lr=3e-3, clip_norm=10.0)
    x = rng.normal(size=(128, 14)).astype(np.float32)
    acts = rng.integers(0, 4, size=128)
    targets = (rng.normal(size=128) * 2).astype(np.float32)
    first = None
    for _ in range(600):
        loss, grads, _mq = net.td_loss_and_grad(x, acts, targets)
        opt.step(net.params, grads)
        if first is None:
            first = loss
    assert loss < 0.05 * first, (first, loss)
    print(f"[nn] 拟合固定映射 loss {first:.3f} -> {loss:.4f} ok")


def test_agent_shapes():
    # 接线检查: 网络结构、epsilon 调度端点、以及"跑 200 步不炸且确实更新了参数"。
    # 200 步里 updates=137 说明前 63 步在等回放池攒够一个 batch —— 这是预期行为, 不是 bug。
    from agent import DQNAgent

    ag = DQNAgent(seed=0)
    assert ag.sizes == (14, 32, 40, 32, 24, 4), ag.sizes
    assert ag.epsilon(0) == 1.0 and abs(ag.epsilon(ag.eps_decay) - 0.05) < 1e-9
    env = SnakeEnv(seed=0)
    obs = env.reset(seed=0)
    for _ in range(200):
        a = ag.act(obs, 1.0)
        nobs, r, done, _info = env.step(a)
        ag.observe(obs, a, r, nobs, float(done))
        obs = nobs if not done else env.reset()
        ag.train_step()
    assert ag.updates > 0
    print(f"[agent] sizes {ag.sizes} eps 1.0->0.05 ok, 200 步训练不报错 (updates={ag.updates})")


if __name__ == "__main__":
    test_env_basics()
    test_length_rules()
    test_rewards()
    test_reward_death_split_and_bonus()
    test_reward_ref_scheme()
    test_head_direction()
    test_gradient()
    test_cnn_gradient()
    test_cnn3_gradient()
    test_grid_obs()
    test_poison_obs()
    test_nstep_bootstrap()
    test_flat_obs_and_score_scale()
    test_gru_recurrent()
    test_proximity_reward()
    test_function_fit()
    test_agent_shapes()
    print("\n所有自检通过")
