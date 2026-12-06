"""把训练好的智能体跑成 GIF (无需窗口, 用于检查视觉效果)。

用法: python render.py --model runs/dqn/best.npz --out runs/dqn/play.gif
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from PIL import Image, ImageDraw

import theme
from loader import load_agent, make_env

# 固定像素布局: 画布尺寸只由 env.size 决定, 不随窗口变化 ——
# 导出 GIF 要的是可复现的尺寸, 所以这里不像 watch_train.py 那样按窗口实时缩放。
# 顶部 HUD 高度单独留出来, 因此棋盘原点永远是 (PAD, PAD + HUD), y 向下为正。
CELL = 26
PAD = 10
HUD = 34


# 单帧渲染: 每帧全量重画 (不维护增量/脏区), 因为导出是一次性的, 简单比对快重要。
def draw_frame(env, step, score, eps_note=""):
    # env.body / food / poison 都是 (x, y) 格坐标, 原点左上、x 向右、y 向下,
    # 与 env.DIRS 的 上(0,-1)/右(1,0) 定义一致; 这里不做任何翻转, 屏幕方向 = 训练方向。
    n = env.size
    w = n * CELL + 2 * PAD
    h = n * CELL + 2 * PAD + HUD
    img = Image.new("RGB", (w, h), (18, 20, 24))
    d = ImageDraw.Draw(img)
    for y in range(n):
        for x in range(n):
            x0 = PAD + x * CELL
            y0 = PAD + HUD + y * CELL
            fill = (30, 34, 40) if (x + y) % 2 == 0 else (36, 41, 48)
            d.rectangle([x0, y0, x0 + CELL - 1, y0 + CELL - 1], fill=fill)
    # 果子画成圆、毒果画成带叉的方框: 形状 + 颜色双通道区分, 缩到小尺寸也认得出。
    if env.food is not None:
        x0 = PAD + env.food[0] * CELL
        y0 = PAD + HUD + env.food[1] * CELL
        d.ellipse([x0 + 5, y0 + 5, x0 + CELL - 6, y0 + CELL - 6], fill=theme.FOOD_RGB)
    if env.poison is not None:
        x0 = PAD + env.poison[0] * CELL
        y0 = PAD + HUD + env.poison[1] * CELL
        d.rectangle([x0 + 3, y0 + 3, x0 + CELL - 4, y0 + CELL - 4], fill=theme.POISON_RGB)
        d.line([x0 + 8, y0 + 8, x0 + CELL - 8, y0 + CELL - 8], fill=theme.POISON_MARK_RGB, width=2)
        d.line([x0 + CELL - 8, y0 + 8, x0 + 8, y0 + CELL - 8], fill=theme.POISON_MARK_RGB, width=2)
    # 这里的 +1 / -2 (以及上面的 -1) 都是"留 1px 缝"的内缩: PIL 的 rectangle/ellipse
    # 两端都是闭区间, 和 tkinter 画布的习惯差 1px, 少减一点相邻蛇身就会粘成一片。
    n_body = len(env.body)
    for i, (x, y) in enumerate(env.body):
        x0 = PAD + x * CELL
        y0 = PAD + HUD + y * CELL
        fill = theme.HEAD_RGB if i == 0 else theme.body_color_rgb(i, n_body)
        d.rectangle([x0 + 1, y0 + 1, x0 + CELL - 2, y0 + CELL - 2], fill=fill)
    # 蛇头朝向: 头格里朝行进方向的瞳孔 (与 tkinter 版保持一致的观感)
    hx, hy = env.body[0]
    ex, ey = theme.head_eye_offset(env.dir)
    cx = PAD + hx * CELL + CELL / 2 + ex * CELL
    cy = PAD + HUD + hy * CELL + CELL / 2 + ey * CELL
    r = max(1.5, CELL * 0.14)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=theme.HEAD_EYE_RGB)
    d.text((PAD, 8), f"step {step:>4}   score {score:>2}   len {len(env.body):>3}{eps_note}", fill=(230, 230, 230))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/dqn/best.npz")
    ap.add_argument("--out", default="runs/dqn/play.gif")
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--fps", type=int, default=14)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--p-poison", type=float, default=0.35)
    ap.add_argument("--epsilon", type=float, default=0.0)
    args = ap.parse_args()

    # load_agent / make_env 从权重文件自带的 spec 里读 policy 和 obs_shape, 会自动适配
    # MLP 的 14 维向量与 CNN 的 (4,16,16) 网格两种权重 —— 所以这里绝不能写死 14 维,
    # 也不能自己 new SnakeEnv(), 否则拿 CNN 权重时会因观测形状不匹配直接报错。
    agent = load_agent(args.model)
    env = make_env(args.model, seed=args.seed, p_poison=args.p_poison)
    # 整段 GIF 共用一份帧列表, 多个回合首尾相接成一段连续动画 (回合边界靠 HUD 上的 ep 标识)。
    frames = []
    for k in range(args.episodes):
        obs = env.reset(seed=args.seed + k)
        score = 0
        done = False
        t = 0
        frames.append(draw_frame(env, t, score, f"   ep {k + 1}/{args.episodes}"))
        # t < 2000 是硬上限: 策略若学会绕圈既不死也不触发 patience 截断, 导出脚本不能挂住。
        while not done and t < 2000:
            a = agent.act(obs, args.epsilon)
            obs, _r, done, info = env.step(a)
            score = info["score"]
            t += 1
            frames.append(draw_frame(env, t, score, f"   ep {k + 1}/{args.episodes}"))
        print(f"episode {k + 1}: score {score} steps {t} length {len(env.body)} death {info.get('death')}")

    # GIF 的 duration 单位是毫秒而不是 fps, 所以要 1000/fps; loop=0 在 GIF 规范里表示
    # "无限循环", 不是"循环 0 次"。optimize=True 会重算调色板, 帧多时能明显压小文件。
    # 输出目录可能不存在: PIL 的 save 不会替你建父目录, 直接抛 FileNotFoundError
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    frames[0].save(
        args.out, save_all=True, append_images=frames[1:],
        duration=int(1000 / max(1, args.fps)), loop=0, optimize=True,
    )
    print(f"gif -> {args.out} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
