"""一条命令验收: python accept.py [--model 权重]

逐项检查并打印 PASS/FAIL, 任何一项不过就以非 0 退出码结束。
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import traceback

import numpy as np

CHECKS = []
MODEL = "runs/dqn/best.npz"


def model_path() -> str:
    return MODEL


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn

    return deco


# 验收项 = 用户明确要求过的东西 + 曾经出过错的东西。每项失败都对应一类具体事故:
# 第1项 有人悄悄改了超参 -> 训练结果无法和你定的规格对齐
# 第2/3项 规则或奖励被改坏 -> 学出来的行为不是你想要的
# 第4/5项 反向传播写错 -> 损失会降但策略不涨（最难查的一类）
# 第6项 训练闭环断 -> 跑几百步就 nan / 目标网络从不同步
# 第7项 权重格式和历史不兼容 -> 旧模型打不开
# 第8项 策略真的会玩 + 奖励实现与公式一致 + 没有原地刷分
# 第9项 存档后重开能接着练（用户实际反馈过的问题）
# 第10/11项 界面与导出没坏


@check("超参数符合规格 (MLP 14-32-40-32-24-4 / CNN 4x16x16+256 / batch 64 / 回放池 50k / target 500 / 裁剪 10)")
def spec_check():
    from agent import DQNAgent
    from env import SnakeEnv

    mlp = DQNAgent(obs_shape=(14,), policy="mlp", lr=3e-4, seed=0)
    assert mlp.sizes == (14, 32, 40, 32, 24, 4), mlp.sizes
    cnn = DQNAgent(obs_shape=(4, 16, 16), policy="cnn", lr=3e-4, seed=0)
    assert cnn.online.spec["policy"] == "cnn" and cnn.online.fc == 256, cnn.online.spec
    for ag in (mlp, cnn):
        assert ag.batch_size == 64 and ag.buffer.capacity == 50_000
        assert ag.target_sync == 500 and ag.opt.clip_norm == 10.0 and ag.opt.lr == 3e-4
        assert ag.epsilon(0) == 1.0 and abs(ag.epsilon(ag.eps_decay) - 0.05) < 1e-9
        assert ag.gamma == 0.99
    env = SnakeEnv(seed=0)
    assert (env.size, env.init_len, env.min_len) == (16, 5, 3)
    assert (env.reward_food, env.reward_death) == (8.0, -3.0)
    assert (env.shape_food, env.shape_poison) == (0.5, -0.1) and env.reward_record == 8.0
    assert env.reward_poison == -3.0, env.reward_poison
    assert env.reward_death_self == -5.0, env.reward_death_self
    assert (env.bonus_best_ratio, env.bonus_best_gain) == (0.85, 0.15)
    assert env.obs_shape == (14,)
    grid = SnakeEnv(seed=0, obs_mode="grid")
    assert grid.obs_shape == (4, 16, 16)


@check("环境规则: 果子 +1 / 毒果 -3 / 长度 <3 死亡 / 撞墙 / 撞自己 / 反向忽略 / 网格观测")
def env_rules():
    import sanity

    sanity.test_env_basics()
    sanity.test_length_rules()
    sanity.test_grid_obs()
    sanity.test_poison_obs()


@check("奖励公式: +8 / -3 / +0.5 / -0.1 / +8 / 吃毒果 -3 / 撞自己 -5 / 达标奖励")
def reward_rules():
    import sanity

    sanity.test_rewards()


@check("反向传播与数值梯度一致 (MLP 与 CNN 都要过)")
def grad_check():
    import sanity

    sanity.test_gradient()
    sanity.test_cnn_gradient()


@check("网络能拟合固定映射 (优化器/反向传播没写错)")
def fit_check():
    import sanity

    sanity.test_function_fit()


@check("训练闭环: MLP 2000 步 / CNN 120 步, 损失有限, 目标网络按 500 步同步")
def train_loop():
    from agent import DQNAgent
    from env import SnakeEnv

    rng = np.random.default_rng(0)
    for obs_mode, policy, steps in (("vector", "mlp", 2000), ("grid", "cnn", 120)):
        env = SnakeEnv(seed=0, obs_mode=obs_mode)
        ag = DQNAgent(obs_shape=env.obs_shape, policy=policy, seed=0)
        obs = env.reset(seed=0)
        losses, syncs = [], 0
        for t in range(steps):
            a = ag.act(obs, max(0.05, 1.0 - t / 1000))
            nobs, r, done, info = env.step(a)
            ag.observe(obs, a, r, nobs, float(done and not info["truncated"]), episode_end=done)
            out = ag.train_step()
            if out:
                losses.append(out["loss"])
                syncs += bool(out["synced"])
            obs = nobs if not done else env.reset()
            if obs_mode == "grid":
                assert obs.shape == (4, 16, 16)
        assert losses and np.all(np.isfinite(losses)), f"{policy} 损失异常"
        if policy == "mlp":
            assert ag.updates >= 1936 and syncs >= 3, (ag.updates, syncs)
    del rng


@check("权重存在且能按 spec 重建网络与环境 (老 MLP 格式与新 CNN 格式)")
def weights_exist():
    from loader import load_agent, make_env

    path = model_path()
    assert os.path.exists(path), f"缺少 {path}"
    ag = load_agent(path)
    env = make_env(path)
    assert env.obs_shape == ag.obs_shape, (env.obs_shape, ag.obs_shape)
    obs = env.reset(seed=3)
    assert obs.shape == ag.obs_shape
    assert ag.q_values(obs).shape == (4,)


@check("策略真实对局: 奖励对账 0 步不符, 平均 >= 15 个果子, 原地刷分为 0")
def policy_quality():
    # 这里的门槛是"下限判据", 不是"目标值":
    # 平均 15 个果子远低于实测 25~31, 只是防止模型退化成随机；
    # 截断率必须是 0 —— 一旦出现截断, 说明它在靠原地抖动刷 +0.5 的靠近奖励。
    from verify_rewards import audit

    res = audit(model_path(), episodes=20, seed=777)
    print(
        f"      核对 {res['steps_checked']} 步, 不符 {res['mismatch']} 步; "
        f"平均 {res['mean_score']:.1f} 个果子 / {res['mean_steps']:.0f} 步; "
        f"撞墙 {res['wall_rate']:.0%} 自己 {res['self_rate']:.0%} 截断 {res['trunc_rate']:.0%}"
    )
    assert res["mismatch"] == 0, "奖励实现与规格不一致"
    assert res["mean_score"] >= 15.0, f"平均只有 {res['mean_score']:.1f} 个果子"
    assert res["trunc_rate"] == 0.0, "出现原地抖动刷分(被截断)"


@check("断点续训: 存档后重开, 步数/epsilon/最高分接着上次, 不用从头训练")
def resume_check():
    # 复现用户报过的 bug: 存档 -> 关窗 -> 重开, 结果要从头再练。
    # 根因是只存了权重没存 epsilon 调度, 重开 epsilon 回到 1.0。
    # 所以这里除了比对步数/最高分, 还要断言 epsilon 与上次一致 —— 少了这条, 权重存了也白存。
    import json
    import tkinter as tk

    import watch_train

    out = "runs/accept_resume"
    os.makedirs(out, exist_ok=True)
    for f in ("live.npz", "state.json"):
        p = os.path.join(out, f)
        if os.path.exists(p):
            os.remove(p)

    def args_for():
        a = watch_train.to_argparse.__globals__["argparse"].Namespace(
            seed=1, policy="mlp", lr=3e-4, gamma=0.99, batch_size=64, buffer_size=50_000,
            target_sync=500, clip_norm=10.0, eps_decay=300, n_step=1, p_poison=0.35, r_food=5.0,
            r_death=-3.0, r_approach=0.5, r_poison_approach=-0.1, r_record=8.0, r_poison=-0.5,
            r_death_self=-5.0, r_best_ratio=0.85, r_best_gain=0.15,
            c1=16, c2=64, c3=32, fc=256, backend="numpy", device="auto",
            speed=1, fps=20, out=out, fresh=False, no_train=False,
            train_every=1, threads=0, fast=False,
        )
        return a

    root = tk.Tk()
    root.withdraw()
    try:
        app1 = watch_train.LiveTrainer(root, args_for())
        assert app1.loaded is False
        for _ in range(900):
            app1.step_once()
        steps1, eps1, best1, ep1 = app1.total_steps, app1.agent.epsilon(), app1.best, app1.episodes
        assert eps1 < 0.1, f"epsilon 没降到低位: {eps1}"   # 900 步 / decay 300 应该已经到底
        app1.save()
        app1.on_close()
    finally:
        try:
            root.destroy()
        except Exception:
            pass

    root2 = tk.Tk()
    root2.withdraw()
    try:
        app2 = watch_train.LiveTrainer(root2, args_for())
        assert app2.loaded is True, "没有自动加载上次的权重"
        assert app2.total_steps == steps1, (app2.total_steps, steps1)
        assert abs(app2.agent.epsilon() - eps1) < 1e-6, (app2.agent.epsilon(), eps1)
        assert app2.best == best1 and app2.episodes == ep1, (app2.best, best1, app2.episodes, ep1)
        assert sum(app2.deaths.values()) == ep1, "死因统计没恢复"
        for _ in range(60):
            app2.step_once()
        assert app2.total_steps >= steps1 + 60, (app2.total_steps, steps1)
        app2.save()
        with open(os.path.join(out, "state.json"), encoding="utf-8") as f:
            st = json.load(f)
        assert st["env_steps"] >= steps1 + 60
        app2.on_close()
    finally:
        try:
            root2.destroy()
        except Exception:
            pass


@check("torch 后端与 NumPy 后端数值等价 (同权重同输出)")
def torch_equivalence():
    try:
        import torch  # noqa: F401
    except Exception:
        print("      跳过: 没装 torch")
        return
    import numpy as np

    from cnn import CNN3
    from torch_net import TorchCNN3

    arch = dict(c1=16, c2=64, c3=32, fc=256)
    np_net = CNN3((4, 16, 16), 4, **arch)
    th_net = TorchCNN3((4, 16, 16), 4, **arch, device="cpu")
    th_net.load_np(np_net.params)          # torch 读 NumPy 的权重
    rng = np.random.default_rng(0)
    x = rng.normal(size=(16, 4, 16, 16)).astype(np.float32)
    diff = float(np.abs(np_net.forward(x) - th_net.forward(x)).max())
    acts = rng.integers(0, 4, 16)
    tg = rng.normal(size=16).astype(np.float32)
    loss_np, _g, _mq = np_net.td_loss_and_grad(x, acts, tg)
    loss_th, _mq2, _gn = th_net.train_batch(x, acts, tg)
    print(f"      Q 最大差 {diff:.2e}, loss 差 {abs(loss_np - loss_th):.2e}")
    assert diff < 1e-4, diff
    assert abs(loss_np - loss_th) < 1e-4, (loss_np, loss_th)
    # 反向也要验: NumPy 读 torch 导出的权重, 输出必须一致 (存档格式互通的保证)
    n2 = CNN3((4, 16, 16), 4, **arch)
    for (Wa, ba), (Wb, bb) in zip(n2.params, th_net.params_np()):
        Wa[...] = Wb
        ba[...] = bb
    diff2 = float(np.abs(n2.forward(x) - th_net.forward(x)).max())
    print(f"      反向导入后 Q 最大差 {diff2:.2e}")
    assert diff2 < 1e-4, diff2


@check("可视化: 训练窗口能起能走 (自适应缩放 + 曲线窗口 + 死因窗口)")
def watch_train_check():
    import argparse
    import tkinter as tk

    import watch_train

    args = argparse.Namespace(
        seed=1, policy="mlp", lr=3e-4, gamma=0.99, batch_size=64, buffer_size=50_000,
        target_sync=500, clip_norm=10.0, eps_decay=5000, n_step=1, p_poison=0.35, r_food=5.0,
        r_death=-3.0, r_approach=0.5, r_poison_approach=-0.1, r_record=8.0, r_poison=-0.5,
        r_death_self=-5.0, r_best_ratio=0.85, r_best_gain=0.15,
        speed=1, fps=20, out="runs/accept_gui", fresh=True, no_train=False,
        train_every=1, threads=0, fast=False,
    )
    root = tk.Tk()
    root.withdraw()
    try:
        app = watch_train.LiveTrainer(root, args)
        for _ in range(400):
            app.step_once()
        root.geometry("1100x760")
        root.update()
        app.draw()
        app.draw_chart()
        app.draw_deaths()
        assert app.chart_canvas.winfo_exists() and app.death_canvas.winfo_exists()
        assert app.episodes >= 1 and app.total_steps >= 400
        # --speed 是"仿真限速": 每帧必须严格推进 N 步 (不是绘图节流, 也不许"能多走就多走")
        app.spf = 3
        before = app.total_steps
        for _ in range(5):
            app.tick()
        moved = app.total_steps - before
        assert moved == 15, f"--speed 3 跑 5 帧应推进 15 步, 实际 {moved}"
        assert len(app.loss_hist) > 250, len(app.loss_hist)
        app.on_close()
    finally:
        try:
            root.destroy()
        except Exception:
            pass


@check("可视化: 能导出 GIF")
def gif_check():
    from PIL import Image

    from loader import load_agent, make_env
    from render import draw_frame

    ag = load_agent(model_path())
    env = make_env(model_path(), seed=1234)
    obs = env.reset(seed=1234)
    frames = [draw_frame(env, 0, 0, "  check")]
    done = False
    t = 0
    while not done and t < 600:
        obs, _r, done, info = env.step(ag.act(obs, 0.0))
        t += 1
        frames.append(draw_frame(env, t, info["score"], "  check"))
    os.makedirs("runs/accept", exist_ok=True)
    out = "runs/accept/check.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=60, loop=0, optimize=True)
    assert os.path.getsize(out) > 1000
    im = Image.open(out)
    assert im.n_frames >= 2


@check("图形启动器: 拼出的命令行能被 train.py 接受 (参数全对得上)")
def check_launcher():
    import importlib.util
    import subprocess
    import sys

    import os as _os
    基准目录 = _os.path.dirname(_os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("launcher_mod", _os.path.join(基准目录, "启动器.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import tkinter as tk

    root = tk.Tk()
    root.withdraw()
    try:
        app = mod.启动器(root)
        cmd = app._命令()
        GUI_CMD = app._界面命令()
    finally:
        root.destroy()
    # 两条命令都要校验: 后台训练(train.py) 与 界面训练(watch_train.py)。
    # 命令第一个元素是解释器, 第二个是脚本: 换成绝对路径再喂 --help,
    # 只要启动器拼错一个参数名, argparse 就会以退出码 2 结束。
    待查 = [("后台训练", "train.py", cmd), ("界面训练", "watch_train.py", GUI_CMD)]
    for 名称, 脚本, c in 待查:
        全 = [sys.executable, _os.path.join(基准目录, 脚本)] + c[2:] + ["--help"]
        p = subprocess.run(全, capture_output=True, text=True, encoding="utf-8", errors="replace")
        assert p.returncode == 0, f"{名称}命令的参数 {脚本} 不接受: {p.stderr[-300:]}"
    print(f"      后台/界面两条命令共 {len(cmd)} 个 token, 参数全部被接受")


@check("续训不丢历史最佳: 只有评估分超过 best.npz 才允许覆盖它")
def resume_best_check():
    # 复现过的 bug: --resume 时 best_eval 从 -1e9 重来, 续训后的第一次评估不管多差都算"刷新",
    # 于是之前更好的 best.npz 被静默覆盖 (实测 1.2 分存档被 0.65 分覆盖)。
    # 这里用两次真实 train.py 跑一遍, 断言契约: 首次续训评估 < 历史最佳时, best.npz 字节不变。
    import re
    import shutil
    import subprocess
    import sys

    out = os.path.join("runs", "accept_best")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    基准目录 = os.path.dirname(os.path.abspath(__file__))
    基础 = [sys.executable, os.path.join(基准目录, "train.py"), "--policy", "mlp",
            "--threads", "1", "--eval-episodes", "5", "--log-every", "100", "--out", out]

    def 跑(extra):
        p = subprocess.run(基础 + extra, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        assert p.returncode == 0, f"train.py 退出码 {p.returncode}: {p.stderr[-400:]}"
        return p.stdout

    out1 = 跑(["--steps", "600", "--eval-every", "600"])
    最佳1 = float(re.search(r"最佳贪婪评估得分 = ([\d.]+)", out1).group(1))
    best = os.path.join(out, "best.npz")
    assert os.path.exists(best), "第一次训练没有写出 best.npz"
    快照 = open(best, "rb").read()

    out2 = 跑(["--resume", "--steps", "600", "--eval-every", "300"])
    历史 = re.search(r"历史最佳分 ([\d.]+)", out2)
    assert 历史, f"续训没有恢复历史最佳分:\n{out2[-600:]}"
    assert abs(float(历史.group(1)) - 最佳1) < 1e-6, (float(历史.group(1)), 最佳1)
    各次 = [float(x) for x in re.findall(r"贪婪得分 ([\d.]+)", out2)]
    assert 各次, f"续训期间一次评估都没发生:\n{out2[-600:]}"
    if 各次[0] < 最佳1 - 1e-9:
        assert open(best, "rb").read() == 快照, f"更差的评估 {各次[0]} 覆盖了最佳 {最佳1} 的 best.npz"
        print(f"      历史最佳 {最佳1} > 续训首次评估 {各次[0]} -> best.npz 保持不变")
    else:
        assert open(best, "rb").read() != 快照, "评估刷新了却没写 best.npz"
        print(f"      历史最佳 {最佳1} < 续训首次评估 {各次[0]} -> best.npz 正常刷新")


def main():
    global MODEL
    argv = sys.argv[1:]
    if len(argv) == 2 and argv[0] == "--model":
        MODEL = argv[1]
    elif argv:
        print("用法: python accept.py [--model runs/xxx/best.npz]")
        sys.exit(2)
    ok = 0
    fails = []
    for i, (name, fn) in enumerate(CHECKS, 1):
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                fn()
            ok += 1
            print(f"[{i}/{len(CHECKS)}] PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            fails.append((name, exc, buf.getvalue()))
            print(f"[{i}/{len(CHECKS)}] FAIL  {name}")
            print(f"        {type(exc).__name__}: {exc}")
    print()
    for name, exc, out in fails:
        print(f"--- 失败详情: {name} ---")
        print(out.strip()[-1200:] or str(exc))
    print(f"{ok}/{len(CHECKS)} 项通过" + ("  —— 验收通过" if ok == len(CHECKS) else "  —— 有未通过项"))
    sys.exit(0 if ok == len(CHECKS) else 1)


if __name__ == "__main__":
    main()
