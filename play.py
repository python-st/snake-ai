"""tkinter 窗口: 看 AI 玩 / 自己玩 / 随机策略玩。

用法:
    python play.py                              # 自动找 runs/dqn/best.npz
    python play.py --model runs/dqn/best.npz --speed 12
键位: 方向键 = 自己玩时的转向, 空格 = 暂停, R = 重开, M = 切换 AI/人类/随机, +/- = 调速
"""

from __future__ import annotations

import argparse
import os
import tkinter as tk

import numpy as np

import theme
from env import N_ACTIONS, SnakeEnv
from loader import load_agent, make_env

# 固定像素布局: 窗口尺寸由 env.size * CELL 反推 (见 __init__), 所以同一份代码既能画
# 默认的 16x16 也能画别的棋盘; canvas 不做自适应缩放 —— 这个窗口固定大小, 不需要拉伸。
CELL = 30
PAD = 12
HUD = 40
# M 键按这个顺序循环; MODE_LABEL 只负责 HUD 显示, 键必须与 MODES 一一对应 (改一处要改两处)。
MODES = ("ai", "human", "random")
MODE_LABEL = {"ai": "AI 演示", "human": "你自己玩", "random": "随机策略"}


class SnakeApp:
    def __init__(self, root: tk.Tk, args):
        self.root = root
        self.args = args
        # --model 的默认值 runs/dqn/best.npz 不一定存在 (不同脚本产出的文件名不同),
        # 所以找不到就按"最可能想要"的顺序退让: best -> watch_train 的 live -> last。
        path = args.model
        if not os.path.exists(path):
            for cand in ("runs/dqn/best.npz", "runs/live/live.npz", "runs/dqn/last.npz"):
                if os.path.exists(cand):
                    path = cand
                    break
        # load_agent / make_env 都按权重文件里的 spec 决定网络与环境: MLP 是 (14,) 向量,
        # CNN 是 (4,16,16) 网格 —— 两种权重共用下面这几行, 绝不能写死维度, 也不要自己
        # new SnakeEnv(), 否则观测形状和网络输入对不上, 前向会直接报错。
        self.model_ok = os.path.exists(path)
        if self.model_ok:
            self.agent = load_agent(path)
            self.env = make_env(path, seed=args.seed, p_poison=args.p_poison, allow_reverse=False)
            self.model_path = path
        else:
            # 没有权重也让窗口能开: 用未训练的 DQNAgent 占位, AI 模式自动退化成随机动作
            from agent import DQNAgent

            self.agent = DQNAgent(seed=0)
            self.env = SnakeEnv(seed=args.seed, p_poison=args.p_poison, allow_reverse=False)
            self.model_path = "(未找到权重, AI 模式退化为随机)"
        self.canvas_w = self.env.size * CELL + 2 * PAD
        self.canvas_h = self.env.size * CELL + 2 * PAD + HUD

        # 没权重时默认进人类模式, 免得一开窗就是一条乱撞的蛇
        self.mode = "ai" if self.model_ok else "human"
        self.speed = float(args.speed)
        self.paused = False
        self.obs = self.env.reset(seed=args.seed)
        # 按键与 tick 不同步: 人可能一帧内连按两下, 也可能在两帧之间按, 所以只缓存
        # "最新一次转向"; step_once 取走后立刻清空, 避免一帧里连转两次绕过反向限制。
        self.pending_dir = None
        self.history = []
        self.last_result = ""

        self.canvas = tk.Canvas(root, width=self.canvas_w, height=self.canvas_h, highlightthickness=0, bg="#12141a")
        self.canvas.pack()
        root.bind("<Key>", self.on_key)
        root.title("贪吃蛇 Double-DQN")
        self.render()
        self.tick()

    # -------------------------------------------------------------- 输入
    def on_key(self, event):
        k = event.keysym
        # 键位 -> 动作编号, 顺序必须与 env.DIRS 的 上/右/下/左 一致 (0..3);
        # 换成别的顺序, 蛇会往按下的反方向走。
        mapping = {"Up": 0, "Right": 1, "Down": 2, "Left": 3}
        if k in mapping:
            self.pending_dir = mapping[k]
        elif k == "space":
            self.paused = not self.paused
        elif k in ("r", "R"):
            self.obs = self.env.reset()
            self.history = []
            self.last_result = ""
        elif k in ("m", "M"):
            self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
        elif k in ("plus", "equal", "KP_Add"):
            self.speed = min(40.0, self.speed * 1.5)
        elif k in ("minus", "KP_Subtract"):
            self.speed = max(1.0, self.speed / 1.5)
        elif k in ("q", "Q", "Escape"):
            self.root.destroy()
        self.render()

    # -------------------------------------------------------------- 主循环
    def tick(self):
        if not self.paused:
            self.step_once()
            self.render()
        # speed 是"每秒走几格", 而 tkinter 的 after 要毫秒, 所以是 1000/speed;
        # 分母卡 max(1.0) 是因为 0 会让 delay 爆炸, +/- 键的上限 40 由 on_key 保证。
        delay = int(1000 / max(1.0, self.speed))
        self.root.after(delay, self.tick)

    def step_once(self):
        if self.mode == "human":
            # 没按键就沿用当前方向继续走 (不是停下): pending_dir 为 None 时退回 env.dir
            a = self.pending_dir if self.pending_dir is not None else self.env.dir
            self.pending_dir = None
        elif self.mode == "random":
            # 动作空间大小取自 env.N_ACTIONS (4 = 上/右/下/左), 不用 agent.n_actions,
            # 因为无权重时 agent 只是个没训练的占位对象
            a = int(np.random.randint(0, N_ACTIONS))
        else:
            a = self.agent.act(self.obs, 0.0) if self.model_ok else int(np.random.randint(0, N_ACTIONS))

        # 演示模式不训练, 所以丢弃 reward; done 既可能是真死亡, 也可能是 patience 超时
        # 截断 (info["truncated"]), 两者在 HUD 上都按"死因"统一展示。
        self.obs, _r, done, info = self.env.step(a)
        if done:
            self.last_result = f"得分 {info['score']}  长度 {info['length']}  死因 {info.get('death') or 'trunc'}"
            self.history.append(info["score"])
            # 只留最近 8 局: HUD 只有一行, 再多画不下也看不清
            self.history = self.history[-8:]
            self.obs = self.env.reset()

    # -------------------------------------------------------------- 绘制
    def render(self):
        c = self.canvas
        # 每帧全量重画: 棋盘最多 256 格, 全画比维护增量便宜, 也不会残留脏像素。
        # 场景坐标 (x, y) 直接映射到像素 (PAD + x*CELL, PAD + HUD + y*CELL), 不做翻转 ——
        # 与 env.DIRS 的 上(0,-1)/右(1,0) 一致, 屏幕上的方向就是训练时的方向。
        c.delete("all")
        n = self.env.size
        for y in range(n):
            for x in range(n):
                x0 = PAD + x * CELL
                y0 = PAD + HUD + y * CELL
                c.create_rectangle(x0, y0, x0 + CELL, y0 + CELL,
                                   fill=("#1e222a" if (x + y) % 2 == 0 else "#242932"), width=0)
        if self.env.food is not None:
            x, y = self.env.food
            x0 = PAD + x * CELL
            y0 = PAD + HUD + y * CELL
            c.create_oval(x0 + 6, y0 + 6, x0 + CELL - 6, y0 + CELL - 6, fill=theme.FOOD, width=0)
        if self.env.poison is not None:
            x, y = self.env.poison
            x0 = PAD + x * CELL
            y0 = PAD + HUD + y * CELL
            c.create_rectangle(x0 + 3, y0 + 3, x0 + CELL - 3, y0 + CELL - 3, fill=theme.POISON, width=0)
            c.create_line(x0 + 8, y0 + 8, x0 + CELL - 8, y0 + CELL - 8, fill=theme.POISON_MARK, width=2)
            c.create_line(x0 + CELL - 8, y0 + 8, x0 + 8, y0 + CELL - 8, fill=theme.POISON_MARK, width=2)
        n_body = len(self.env.body)
        for i, (x, y) in enumerate(self.env.body):
            x0 = PAD + x * CELL
            y0 = PAD + HUD + y * CELL
            fill = theme.HEAD if i == 0 else theme.body_color(i, n_body)
            c.create_rectangle(x0 + 1, y0 + 1, x0 + CELL - 1, y0 + CELL - 1, fill=fill, width=0)
        # 蛇头朝向: 头格里一个朝行进方向的瞳孔
        hx, hy = self.env.body[0]
        ex, ey = theme.head_eye_offset(self.env.dir)
        cx = PAD + hx * CELL + CELL / 2 + ex * CELL
        cy = PAD + HUD + hy * CELL + CELL / 2 + ey * CELL
        r_pupil = max(1.0, CELL * 0.14)
        c.create_oval(cx - r_pupil, cy - r_pupil, cx + r_pupil, cy + r_pupil,
                      fill=theme.HEAD_EYE, width=0)

        # HUD 画在棋盘上方的独立留白里 (HUD = 40px), 所以棋盘起笔的 y 是 PAD + HUD
        hud1 = f"{MODE_LABEL[self.mode]}  长度 {len(self.env.body)}  速度 {self.speed:.1f}{'  [暂停]' if self.paused else ''}"
        c.create_text(PAD, 13, anchor="w", text=hud1, fill="#e6e6e6")
        hist = "最近: " + (", ".join(str(s) for s in self.history) if self.history else "-")
        c.create_text(PAD, 29, anchor="w", text=f"{self.last_result}   {hist}", fill="#9aa4b2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/dqn/best.npz")
    ap.add_argument("--speed", type=float, default=10.0, help="每秒走多少格")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--p-poison", type=float, default=0.35)
    args = ap.parse_args()
    root = tk.Tk()
    SnakeApp(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
