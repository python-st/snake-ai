"""实时观看训练: 一边训练一边看 AI 玩。

窗口:
  主窗口  = 棋盘 (随窗口缩放, 最大化/拖拽都不变形) + 状态栏 + 按钮
  曲线窗口 = 独立的每局得分折线图, 纵轴固定 0~255
  死因窗口 = 死因统计表 (墙/自己/毒果/超时/通关)

关掉界面会存权重和训练状态; 下次启动自动接着上次的进度继续 (不用从头训练)。

用法:
    python watch_train.py                 # 接着 runs/live 里的进度继续
    python watch_train.py --fresh         # 从零开始 (旧权重备份成 live_old.npz)
    python watch_train.py --policy mlp    # 用旧的 14 维 MLP (默认 cnn)
    python watch_train.py --speed 4       # 每帧走几步
"""

from __future__ import annotations

import argparse
import json
import os
import time
import tkinter as tk

import numpy as np

import theme
from agent import DQNAgent
from env import SnakeEnv
from loader import load_agent, make_env, read_spec

# ---- 曲线窗口的两个量程常量 ----
# BEST_CAP: 16x16 棋盘共 256 格, 蛇一开始占 1 格, 所以理论满局 255 分 —— 这是固定纵轴的上界。
# CHART_EPISODES: 只画最近 400 局。训练几万局全画会糊成一条线, 而且每帧要遍历的点数
# 直接决定重绘耗时 (曲线窗口每次缩放都要重算)。
BEST_CAP = 255          # 曲线纵轴上限 (16x16 最多 256 格)
CHART_EPISODES = 400    # 曲线最多画多少个回合


# 这些超参只在"新建 agent"时生效: 一旦加载到旧权重, agent.load() 会用 npz 里的 schedule
# 覆盖 lr/gamma/n_step/eps_*, 所以在这里改值不会破坏续训进度。
def to_argparse():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--backend", choices=("numpy", "torch"), default="numpy",
                   help="torch 后端可用 GPU (--device cuda)")
    p.add_argument("--device", default="auto", help="torch 后端: auto/cpu/cuda/dml")
    p.add_argument("--c1", type=int, default=16, help="CNN 第一层卷积通道数")
    p.add_argument("--c2", type=int, default=64, help="CNN 第二层卷积通道数 (与 train.py 对齐)")
    p.add_argument("--c3", type=int, default=32, help="CNN 第三层卷积通道数 (cnn3/cnn_gru)")
    p.add_argument("--threads", type=int, default=0, help="torch CPU 线程数, 0 = 自动")
    p.add_argument("--r-scale", type=float, default=1.0,
                   help="奖励整体缩放: 0.1 把 O(10) 拉到 O(1), 配合 --huber 1 才稳定 (不改变最优策略)")
    p.add_argument("--huber", type=float, default=1.0,
                   help="Huber 损失的 δ; 奖励量级 O(10) 时 δ=1 会让梯度长期处于线性区, 建议 10")
    p.add_argument("--fast", action="store_true",
                   help="速度预设: train-every 4 + 8 线程 (实测 23 -> 85 步/秒)")
    p.add_argument("--fc", type=int, default=256, help="CNN 全连接宽度; 0 = 展平后直接出 Q 值")
    p.add_argument("--policy", choices=("cnn", "cnn3", "mlp", "cnn_gru"), default="cnn")
    p.add_argument("--gru", type=int, default=256, help="GRU 隐藏维度 (仅 --policy cnn_gru)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--train-every", type=int, default=1,
                   help="每 N 个环境步做 1 次梯度更新 (越大越快, 每单位经验学得越少)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--buffer-size", type=int, default=50_000)
    p.add_argument("--target-sync", type=int, default=500)
    p.add_argument("--clip-norm", type=float, default=10.0)
    p.add_argument("--eps-decay", type=int, default=50_000)
    p.add_argument("--n-step", type=int, default=1)
    p.add_argument("--p-poison", type=float, default=0.35)
    p.add_argument("--r-food", type=float, default=8.0)
    p.add_argument("--r-death", type=float, default=-3.0)
    p.add_argument("--r-approach", type=float, default=0.5)
    p.add_argument("--r-poison-approach", type=float, default=-0.1)
    p.add_argument("--r-record", type=float, default=8.0)
    p.add_argument("--r-poison", type=float, default=-3.0)
    p.add_argument("--r-death-self", type=float, default=-5.0)
    p.add_argument("--r-proximity", type=float, default=0.0,
                   help="离果子近就每步给一点: k*(1-d/dmax), 建议 0.01~0.03; 0 = 关闭")
    p.add_argument("--score-ref", type=float, default=50.0, help="得分缩放的参考分 (到它就拉满)")
    p.add_argument("--score-gain", type=float, default=1.0, help="奖励放大系数; 0 = 关闭")
    p.add_argument("--score-shrink", type=float, default=0.7, help="惩罚缩小系数; 0 = 关闭")
    p.add_argument("--reward-scheme", choices=("mine", "ref"), default="mine",
                   help="mine=当前方案; ref=借鉴 snake-ai-master: 长度缩放 + 对称塑形")
    p.add_argument("--r-best-ratio", type=float, default=0.85)
    p.add_argument("--r-best-gain", type=float, default=0.15)
    p.add_argument("--speed", type=int, default=1,
                   help="每帧严格走几步 (仿真限速, 不是绘图节流); 0 = 不限速, 一帧里按时间预算尽量多走")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--out", type=str, default="runs/live")
    p.add_argument("--obs-flat", action="store_true",
                   help="256 维整盘观测 (只对 --policy mlp 有效)")
    p.add_argument("--fresh", action="store_true", help="忽略已有权重, 从头训练")
    p.add_argument("--no-train", action="store_true", help="只观察不训练")
    p.add_argument("--selftest", type=int, default=0,
                   help="跑 N 步就退出, 用于验证打包后的 exe 能否启动")
    args = p.parse_args()
    args._defaults = {k: v for k, v in vars(p.parse_args([])).items()}
    return args


class LiveTrainer:
    def __init__(self, root: tk.Tk, args):
        self.root = root
        self.args = args
        self.out_dir = args.out
        os.makedirs(self.out_dir, exist_ok=True)
        self.weights = os.path.join(self.out_dir, "live.npz")
        self.state_path = os.path.join(self.out_dir, "state.json")

        # _build 的第三项 loaded 只表示"权重真的加载成功"; 从零开始时不能去读 state.json,
        # 否则会把上一个模型的回合数/死因统计贴到一条全新的蛇上。
        self.env, self.agent, self.loaded = self._build()
        self.obs = self.env.reset(seed=args.seed)
        # spf = 每帧严格走几步 (steps per frame)。0 = 不限速 (按时间预算装满一帧)。
        # 这是"仿真限速": 决定每帧真正推进多少环境步, 与绘制无关 —— 绘制始终每帧一次。
        self.spf = max(0, int(args.speed))
        self.train_on = not args.no_train
        self.greedy = False
        self.paused = False

        # 步数是 epsilon 调度的唯一输入 (agent.epsilon(env_steps)), 必须和权重一起续上。
        # getattr 兜底是为了兼容没有 env_steps 属性的老 agent 文件。
        self.total_steps = int(getattr(self.agent, "env_steps", 0))
        self.episodes = 0
        self.scores: list[int] = []
        self.loss_hist: list[float] = []
        self.best = 0
        self.last_death = "-"
        self.last_q = 0.0
        # 死因键和 env 的返回值一一对应: wall/self/poison_shrink 来自 _dead(),
        # trunc 是 patience 超时截断, win 是填满棋盘。init / restart / save 三处必须同集合,
        # 否则统计会悄悄分裂成两套 (旧 state.json 缺键时 _load_state 的 update 会补 0)。
        self.deaths = {"wall": 0, "self": 0, "poison_shrink": 0, "trunc": 0, "win": 0}
        if self.loaded:
            self._load_state()

        self._build_ui()
        self.last_chart = 0.0
        # 子窗口的脏标记: 只有新回合结束/统计变化时才需要重画
        self._chart_dirty = True
        self._deaths_dirty = True
        # 真实吞吐 (步/秒, 回合/分), 供 HUD 显示
        self.sps = 0.0
        self.epm = 0.0
        self._rate_t = time.time()
        self._rate_steps = 0
        self._rate_eps = 0
        # 主循环用 tk.after 自递归驱动, 而不是 while+sleep: 这样窗口事件 (拖动/按键/重绘)
        # 始终能被处理。after_id 必须留着, 关窗时要 after_cancel, 否则控件销毁后回调
        # 还在队列里, 会抛 TclError。
        self.after_id = root.after(int(1000 / args.fps), self.tick)

    # ------------------------------------------------------------ 构建
    def _build(self):
        a = self.args
        # 奖励塑形全部走 kwargs: env.py 里没有硬编码超参, 训练可视化 / 命令行训练脚本 /
        # 验收脚本才能用不同配置跑同一套环境逻辑。
        env_kw = dict(
            seed=a.seed, p_poison=a.p_poison, reward_food=a.r_food, reward_death=a.r_death,
            shape_food=a.r_approach, shape_poison=a.r_poison_approach, reward_record=a.r_record,
            reward_poison=a.r_poison, reward_death_self=a.r_death_self,
            bonus_best_ratio=a.r_best_ratio, bonus_best_gain=a.r_best_gain,
            proximity_food=getattr(a, "r_proximity", 0.0),
            reward_scale=getattr(a, "r_scale", 1.0),
            score_ref=getattr(a, "score_ref", 50.0),
            score_reward_gain=getattr(a, "score_gain", 1.0),
            score_penalty_shrink=getattr(a, "score_shrink", 0.7),
            **(dict(death_scale_len=7.0, food_scale_len=1.0, shape_symmetric=True)
               if getattr(a, "reward_scheme", "mine") == "ref" else {}),
        )
        # --fresh 或权重不存在 -> 从零开始。读权重失败时降级为新建 agent, 旧文件留在原地
        # (不删), 方便事后拷出来查为什么读不动。
        if os.path.exists(self.weights) and not a.fresh:
            try:
                agent = load_agent(self.weights,
                                   backend=getattr(a, "backend", "numpy"),
                                   device=getattr(a, "device", "auto"))
                env = make_env(self.weights, **env_kw)
                print(f"[加载] {self.weights}：策略={agent.policy} 已训步数={agent.env_steps} 更新次数={agent.updates}")
                return env, agent, True
            except Exception as exc:
                print(f"[提示] 读取旧权重失败，改为从头训练：{exc}")
        # 新建时的网络形状由 --policy 决定: cnn = (4,16,16) 网格, mlp = (14,) 向量;
        # 下面的 env 观测模式必须跟着一起切, 否则 obs_shape 和网络输入维度对不上。
        # cnn_gru 只有 PyTorch 实现: 忘了加 --backend torch 时自动纠正, 而不是让人对着报错猜
        if a.policy == "cnn_gru" and getattr(a, "backend", "numpy") != "torch":
            print("[提示] cnn_gru 需要 PyTorch，已自动切换为 torch 后端（CPU）")
            a.backend, a.device = "torch", "cpu"
        agent = DQNAgent(obs_shape=(4, 16, 16) if a.policy in ("cnn", "cnn3", "cnn_gru") else (14,),
                         policy=a.policy, cnn_c1=getattr(a, "c1", 16),
                         cnn_gru_hidden=getattr(a, "gru", 256),
                         huber=getattr(a, "huber", 1.0),
                         threads=getattr(a, "threads", 0),
                         cnn_c2=getattr(a, "c2", 32), cnn_c3=getattr(a, "c3", 32),
                         cnn_fc=getattr(a, "fc", 512),
                         backend=getattr(a, "backend", "numpy"),
                         device=getattr(a, "device", "auto"),
                         lr=a.lr, gamma=a.gamma, batch_size=a.batch_size,
                         buffer_size=a.buffer_size, target_sync=a.target_sync, clip_norm=a.clip_norm,
                         eps_decay=a.eps_decay, n_step=a.n_step, seed=a.seed)
        obs_mode = ("grid" if a.policy in ("cnn", "cnn3", "cnn_gru")
                    else ("flat" if getattr(a, "obs_flat", False) else "vector"))
        env = SnakeEnv(obs_mode=obs_mode, **env_kw)
        return env, agent, False

    def _load_state(self):
        # state.json 存的是 npz 里没有的东西: 回合数、得分序列、最高分、死因统计。
        # 读失败一律静默跳过 —— 文件缺失或写到一半都不该阻塞开窗, 权重本身还能用。
        try:
            with open(self.state_path, "r", encoding="utf-8") as f:
                st = json.load(f)
        except Exception:
            return
        self.total_steps = int(st.get("env_steps", self.total_steps))
        # 续训的两个半边缺一不可:
        #   ① npz 里的 schedule (eps_start/eps_end/eps_decay) 由 agent.load() 已经恢复;
        #   ② 这里的 env_steps 决定进度 t, 因为 epsilon = start + min(1, t/decay)*(end-start)。
        # 只恢复 ① 而 t 从 0 开始, epsilon 就会回弹到 eps_start = 1.0, 界面上看着像一夜白练,
        # 实际是探索率被打回满值 —— 所以步数必须从 state.json 灌回 agent。
        self.agent.env_steps = self.total_steps      # 关键: epsilon 接着上次继续, 不会退回 1.0
        self.episodes = int(st.get("episodes", 0))
        # 只取尾部 5000 条, 与 save() 的上限一致: 手改过的 state.json 塞进超大列表会拖慢
        # 每一帧的 np.mean 与 chart 绘制。
        self.scores = [int(x) for x in st.get("scores", [])][-5000:]
        self.best = int(st.get("best", 0))
        # 用 update 而不是整体替换: 旧 state.json 缺少新加的死因键时, 保留 __init__ 里的 0 初值。
        self.deaths.update({k: int(v) for k, v in st.get("deaths", {}).items()})
        # 环境的 history_best 与界面上的 best 是同一口径 (训练期最好的单局分数),
        # 恢复它才能让"达标奖励"接着旧门槛算, 而不是从 0 重新爬
        if "history_best" in st:
            self.env.set_history_best(int(st["history_best"]))
        print(f"[续训] 已进行 {self.episodes} 回合，历史最高 {self.best}，探索率 {self.agent.epsilon():.3f}")

    def _build_ui(self):
        r = self.root
        r.title(f"贪吃蛇 Double-DQN 训练可视化 — {self.agent.policy.upper()}")

        bar = tk.Frame(r)
        bar.pack(side="bottom", fill="x")
        # 慢: 至少到 1 步/帧 (1//2=0 会被当成"不限速", 那是加速不是减速)
        # 快: 从"不限速"(0) 按一次直接回到 2 步/帧, 否则 0*2 还是 0 会卡住
        for label, cmd in (("暂停/继续", self.toggle_pause),
                           ("慢一点", lambda: self.set_speed(max(1, self.spf // 2))),
                           ("快一点", lambda: self.set_speed(2 if self.spf == 0 else self.spf * 2)),
                           ("只观察", self.toggle_train), ("ε 归零", self.toggle_greedy),
                           ("保存", self.save), ("从头训练", self.restart),
                           ("纵轴 固定/自适应", self.toggle_axis)):
            tk.Button(bar, text=label, command=cmd).pack(side="left", padx=2, pady=3)

        tk.Label(r, anchor="w", font=("Consolas", 9), bg="#0e1015", fg="#7f8a99", padx=8,
                 text="空格 暂停/继续   +/- 调速   G ε归零   T 冻结训练   Y 纵轴   S 保存   R 重开   Q 退出"
                 ).pack(side="bottom", fill="x")

        self.hud = tk.Label(r, anchor="w", justify="left", font=("Consolas", 10),
                            bg="#0e1015", fg="#e6e6e6", padx=8, pady=3)
        self.hud.pack(side="top", fill="x")

        self.canvas = tk.Canvas(r, bg="#12141a", highlightthickness=0)
        self.canvas.pack(side="top", fill="both", expand=True)
        # 棋盘边长不写死, 而是每次窗口尺寸变化 (<Configure> 事件) 都回调 draw(),
        # 由 draw() 按"当前画布的像素宽高"重算格子边长与居中偏移:
        #   - 最大化 / 拖拽窗口时立即跟着变, 不需要重启或滚动条;
        #   - cell 取 min(w//n, h//n), 所以窗口拉成长方形时格子仍是正方形 (只缩放不拉伸),
        #     窗口被拉宽拉扁时棋盘都不会被抻变形。
        self.canvas.bind("<Configure>", lambda e: self.draw())

        r.bind("<Key>", self.on_key)
        r.protocol("WM_DELETE_WINDOW", self.on_close)
        # 曲线纵轴默认固定 0~255, 而不是自适应: 训练早期得分只有 0~3, 自适应量程会把这个
        # 区间的抖动放大成满屏锯齿, 看起来像"在剧烈进步"; 固定量程把这点抖动压扁, 一眼就能
        # 判断到底有没有起色, 也方便不同训练进程横向对比同一张图。
        # 需要看细节时按 Y (或点"纵轴 固定/自适应") 切到自适应: 上界取数据最大值向上
        # 取整到 8 的倍数 (至少 8), 这样早期也能看清涨落。
        self.chart_fixed = True      # True = 纵轴固定 0~255 (按需求), False = 自适应
        self.chart_win = self.death_win = None
        self.open_chart()
        self.open_deaths()

    # ------------------------------------------------------------ 子窗口
    def open_chart(self):
        # 曲线/死因是独立的 Toplevel 而不是主窗口里的面板: 可以单独拖到第二块屏,
        # 而且关掉它不影响训练继续 (所以 draw_chart 里要先判 winfo_exists)。
        win = tk.Toplevel(self.root)
        win.title("每局得分曲线 (纵轴 0~255)")
        win.geometry("760x420")
        win.rowconfigure(0, weight=1)
        win.columnconfigure(0, weight=1)
        cv = tk.Canvas(win, bg="#0e1015", highlightthickness=0)
        cv.grid(row=0, column=0, sticky="nsew")
        # 缩放子窗口时重画: 刻度和折线都按新的像素尺寸重算, 不做缓存
        cv.bind("<Configure>", lambda e: self.draw_chart())
        self.chart_win, self.chart_canvas = win, cv
        # 关窗时把引用置 None: draw_chart 靠它判断子窗口还在不在, 留个悬空引用会抛 TclError
        win.protocol("WM_DELETE_WINDOW", lambda: (self.chart_win.destroy(), setattr(self, "chart_win", None)))

    def open_deaths(self):
        win = tk.Toplevel(self.root)
        win.title("死因统计")
        win.geometry("460x300")
        win.rowconfigure(0, weight=1)
        win.columnconfigure(0, weight=1)
        cv = tk.Canvas(win, bg="#0e1015", highlightthickness=0)
        cv.grid(row=0, column=0, sticky="nsew")
        cv.bind("<Configure>", lambda e: self.draw_deaths())
        self.death_win, self.death_canvas = win, cv
        win.protocol("WM_DELETE_WINDOW", lambda: (self.death_win.destroy(), setattr(self, "death_win", None)))

    # ------------------------------------------------------------ 交互
    def on_key(self, event):
        # 用 keysym 而不是 char: '+' 在不同键盘布局上可能是 plus / equal / KP_Add, 小键盘
        # 必须单独列; 字母同时列大小写因为按住 Shift 时 keysym 变成大写。
        k = event.keysym
        if k == "space":
            self.toggle_pause()
        elif k in ("plus", "equal", "KP_Add"):
            self.set_speed(2 if self.spf == 0 else self.spf * 2)
        elif k in ("minus", "KP_Subtract"):
            self.set_speed(max(1, self.spf // 2))
        elif k in ("g", "G"):
            self.toggle_greedy()
        elif k in ("t", "T"):
            self.toggle_train()
        elif k in ("y", "Y"):
            self.toggle_axis()
        elif k in ("s", "S"):
            self.save()
        elif k in ("r", "R"):
            self.restart()
        elif k in ("q", "Q", "Escape"):
            self.on_close()

    def toggle_pause(self):
        self.paused = not self.paused
        self.draw()

    def set_speed(self, value):
        # 范围 0~256 步/帧: 0 = 不限速, 太大则一帧要算几百步, 界面会明显卡顿。
        # 调用方已把 0 和 1 的边界处理好, 这里只负责夹紧到 0~256。
        self.spf = int(min(256, max(0, value)))
        self.draw()

    def toggle_train(self):
        self.train_on = not self.train_on
        self.draw()

    def toggle_greedy(self):
        self.greedy = not self.greedy
        self.draw()

    def toggle_axis(self):
        # 标题里同步显示当前量程, 否则切了看不出差别 (图里也有文字提示)
        self.chart_fixed = not self.chart_fixed
        self._chart_dirty = True
        if self.chart_win is not None and self.chart_win.winfo_exists():
            self.chart_win.title("每局得分曲线 (" + ("纵轴 0~255)" if self.chart_fixed else "纵轴自适应)"))
        self.draw_chart()

    def save(self):
        # 两份文件缺一不可: npz 存权重 + 训练调度 (schedule) + 步数, 供 loader 直接重建;
        # state.json 存回合数 / 得分序列 / 最高分 / 死因这些只给界面看的历史。
        # 分开的意义: train.py 等脚本只读 npz 就够, 不必解析界面状态。
        # 界面上的 best 与环境的 history_best 是同一口径, 保存前对齐, 避免两条记录慢慢分叉
        self.env.set_history_best(max(self.best, self.env.history_best))
        self.agent.save(self.weights)
        state = {
            "env_steps": int(self.total_steps), "episodes": self.episodes,
            # scores 只落最近 5000 局, 与 _load_state 的切片一致: 每次关窗都要秒写,
            # 而图表最多也只画 400 局。
            # saved_at 只为排查"这份 state 是哪次跑出来的"。
            "scores": self.scores[-5000:], "best": self.best, "deaths": self.deaths,
            # 环境侧的跨回合历史最高: 达标奖励的门槛靠它, 不存就会在重启后退化成 0
            "history_best": int(self.env.history_best),
            "policy": self.agent.policy, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        # ensure_ascii=False 让 state.json 人类可读 (排查 epsilon/回合数时可直接手看)
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False)
        print(f"[保存] {self.weights} 与 state.json（步数 {self.total_steps}，回合 {self.episodes}）")

    def restart(self):
        if os.path.exists(self.weights):
            # 先把旧权重改名备份, 而不是删掉: 手滑点了"从头训练"还能救回来。
            # os.replace 是同一磁盘内的原子改名, 会覆盖上一次留下的 _old。
            os.replace(self.weights, self.weights.replace(".npz", "_old.npz"))
        # 复用 _build 里"从零开始"的分支: 置 fresh 后它不会再去加载旧权重
        self.args.fresh = True
        self.env, self.agent, _ = self._build()
        self.obs = self.env.reset(seed=self.args.seed)
        self.agent.reset_hidden()   # 有状态网络: 新一局从零状态起步
        self.total_steps = self.episodes = self.best = 0
        # 内存里的统计也要一起清, 否则曲线和死因窗口还是上一个模型的数字
        self.scores.clear()
        self.loss_hist.clear()
        self.deaths = {"wall": 0, "self": 0, "poison_shrink": 0, "trunc": 0, "win": 0}
        self.last_death = "-"

    def on_close(self):
        # 顺序是: 撤销排队的 tick -> 存盘 -> 销毁根窗口。反过来会在已销毁的控件上继续回调。
        try:
            self.root.after_cancel(self.after_id)
        except Exception:
            pass
        # 一步都没走就关窗时不必写文件, 免得把空状态覆盖到已有进度上
        if self.total_steps:
            self.save()
        self.root.destroy()

    # ------------------------------------------------------------ 训练
    def step_once(self):
        # ε 显式传 self.total_steps, 不让 agent 用内部计数: 界面上的总步数是权威值 (它来自
        # state.json), 两者一旦分叉, HUD 上的 ε 就和实际探索率对不上。
        # 按 G 之后走纯贪心 (ε=0), 用来观察"当前策略的真实水平", 不掺随机动作。
        eps = 0.0 if self.greedy else self.agent.epsilon(self.total_steps)
        a = self.agent.act(self.obs, eps)
        nobs, r, done, info = self.env.step(a)
        if self.train_on:
            # 这两个 done 的语义不同, 必须分开传:
            #   第 5 个参数是"下一状态是否真终止"。超时截断 (truncated) 只是这一局被 env 掐断,
            #   不是死亡, 若当成真终止去 bootstrap, agent 会把"拖到超时"学成死亡;
            #   episode_end 只让 n-step 队列立刻收尾 (否则跨局的半步会挂到下一局)。
            self.agent.observe(self.obs, a, r, nobs, float(done and not info["truncated"]), episode_end=done)
            # train_every: 每 N 步才更新一次, 这是吞吐的第一大杠杆 (batch 64 的一次更新 ≈ 95ms)
            # getattr 兜底: accept.py 等外部调用会手工构造 Namespace, 不一定带新参数
            te = max(1, int(getattr(self.args, "train_every", 1)))
            out = self.agent.train_step() if self.total_steps % te == 0 else None
            if out:
                self.loss_hist.append(out["loss"])
                self.last_q = out["mean_q"]
                # 分批砍头 (超过 800 才删最老 200) 而不是每步 pop(0): 摊销 O(1),
                # 保留最近 800 个对算 loss 均值绰绰有余。
                if len(self.loss_hist) > 800:
                    del self.loss_hist[:200]
        self.obs = nobs
        self.total_steps += 1
        if done:
            score = int(info["score"])
            self.scores.append(score)
            self._chart_dirty = True
            self._deaths_dirty = True
            # 同样是摊销式裁剪, 上限与 save() 落盘的 [-5000:] 保持一致
            if len(self.scores) > 5000:
                del self.scores[:1000]
            self.best = max(self.best, score)
            self.episodes += 1
            # 三种结束方式互斥, 这个 or 链能把死因唯一定位:
            #   _dead() 已经在 info["death"] 里写了原因 (撞墙/撞自己/毒果缩死);
            #   超时截断时 death 是 None 而 truncated=True; 填满棋盘时 env 直接给 "win"。
            key = info.get("death") or ("trunc" if info.get("truncated") else "win")
            self.deaths[key] = self.deaths.get(key, 0) + 1
            self.last_death = key
            # 局一结束就地 reset, 而不是等 tick 里判: 保证 self.obs 永远是"当前局"的观测,
            # 中间不出现"已 done 但 obs 还是死局"的窗口期。
            self.obs = self.env.reset()

    def tick(self):
        # 加速是"每帧多走几步", 而不是缩短定时器: 定时器周期恒定 (1000/fps), 高倍速时
        # 界面依然流畅, 也不会因为 after(1ms) 把事件循环拖死。
        #
        # 但 --fps 20 + 每帧 1 步 会把吞吐死锁在 20 步/秒 —— 换成小网络后单步只要 12ms,
        # 剩下的 38ms 全在等定时器, 白白浪费。所以这里改成"时间预算":
        # 一帧内尽量多走几步 (最多占 80% 的帧周期), 但每帧仍然只重绘一次, 画面不变慢。
        if not self.paused:
            if self.spf > 0:
                # 严格 N 步/帧: 一帧就推进 N 步, 多了不走、少了也会走满 —— 这是仿真限速, 可复现。
                for _ in range(self.spf):
                    self.step_once()
            else:
                # 0 = 不限速: 用掉这一帧 80% 的时间窗, 能走多少走多少 (绘制仍然一帧一次)
                budget = max(0.002, (1.0 / max(1, self.args.fps)) * 0.8)
                t_end = time.perf_counter() + budget
                done = 0
                while True:
                    self.step_once()
                    done += 1
                    if time.perf_counter() >= t_end or done >= 200:
                        break
            self.draw()
            now = time.time()
            # 真实吞吐统计: 界面上的"步/秒"与"回合/分"是在这里量的, 不是猜的。
            # 它也是"越到后面越慢"这个观感的度量表: 步子/秒不变而回合/分下降 = 每局变长了。
            dt = now - self._rate_t
            if dt >= 0.5:
                self.sps = (self.total_steps - self._rate_steps) / dt
                self.epm = (self.episodes - self._rate_eps) / dt * 60.0
                self._rate_t, self._rate_steps, self._rate_eps = now, self.total_steps, self.episodes
            # 子窗口每 0.25s 才重画, 而且只在"内容真的变了"(有新回合)时才动手:
            # 折线要遍历几百个点还要算 20 局滑动均值, 单次 34ms, 每帧都画纯属浪费。
            if now - self.last_chart > 0.25 and (self._chart_dirty or self._deaths_dirty):
                self.last_chart = now
                if self._chart_dirty:
                    self.draw_chart()
                    self._chart_dirty = False
                if self._deaths_dirty:
                    self.draw_deaths()
                    self._deaths_dirty = False
        # 自递归排下一帧; 每次都要刷新 after_id, on_close 才有东西可以 after_cancel
        self.after_id = self.root.after(int(1000 / self.args.fps), self.tick)

    # ------------------------------------------------------------ 绘制
    def draw(self):
        # 棋盘边长每帧都按画布"当前像素尺寸"重算, 不缓存也不假设窗口多大:
        #   cell = max(4, min(w//n, h//n))
        #     - 取短边除以格数, 保证整块棋盘都放得下;
        #     - 再取 min 保证格子是正方形: 窗口拉成长方形时只缩放不拉伸, 棋盘不变形;
        #     - 下限 4 是保底: 窗口被拖到极小时 cell 会算成 0, create_rectangle 会退化成
        #       零面积, 什么都画不出来。
        #   max(60, winfo_*) 是首帧兜底: 控件刚创建还没布局完时 winfo_width() 返回 1。
        #   ox/oy 是居中偏移: 棋盘永远贴在画布正中, 而不是顶着左上角。
        # 这就是 <Configure> 回调要绑到 draw() 上的原因 —— 窗口一变就按新尺寸重算。
        c = self.canvas
        w = max(60, c.winfo_width())
        h = max(60, c.winfo_height())
        n = self.env.size
        cell = max(4, min(w // n, h // n))
        ox = (w - cell * n) // 2
        oy = (h - cell * n) // 2
        # 静态棋盘格用 tag="bg" 缓存, 只有几何变了才重画。
        # 早先每帧 delete("all") 重画 256 个矩形, 单次 draw 要 9.2ms; 缓存后只剩动态元素 (食物/蛇身)。
        geom = (cell, ox, oy)
        if getattr(self, "_bg_geom", None) != geom:
            c.delete("bg")
            for y in range(n):
                for x in range(n):
                    x0, y0 = ox + x * cell, oy + y * cell
                    # (x+y) 奇偶交替只是背景纹理, 让格子边界可见; 不参与任何逻辑判断
                    c.create_rectangle(x0, y0, x0 + cell, y0 + cell,
                                       fill=("#1e222a" if (x + y) % 2 == 0 else "#242932"),
                                       width=0, tags="bg")
            c.tag_lower("bg")
            self._bg_geom = geom
        # 动态层: 每帧只重画食物/毒果/蛇身
        c.delete("dyn")
        # 果子/毒果/蛇身用的是同一套坐标映射 (ox + x*cell, oy + y*cell): 格坐标 (x, y) 原点
        # 在左上、x 向右、y 向下, 与 env.DIRS 的 上(0,-1)/右(1,0) 一致, 不做任何翻转。
        if self.env.food is not None:
            x, y = self.env.food
            x0, y0 = ox + x * cell, oy + y * cell
            c.create_oval(x0 + cell * .2, y0 + cell * .2, x0 + cell * .8, y0 + cell * .8,
                          fill=theme.FOOD, width=0, tags="dyn")
        if self.env.poison is not None:
            x, y = self.env.poison
            x0, y0 = ox + x * cell, oy + y * cell
            c.create_rectangle(x0 + cell * .12, y0 + cell * .12, x0 + cell * .88, y0 + cell * .88,
                               fill=theme.POISON, width=0, tags="dyn")
            c.create_line(x0 + cell * .3, y0 + cell * .3, x0 + cell * .7, y0 + cell * .7,
                          fill=theme.POISON_MARK, width=2, tags="dyn")
            c.create_line(x0 + cell * .7, y0 + cell * .3, x0 + cell * .3, y0 + cell * .7,
                          fill=theme.POISON_MARK, width=2, tags="dyn")
        # env.body[0] 是头 (env.step 的移动逻辑把新头插到 0 位), 所以头部单独上色,
        # 其余格子按 i/(n-1) 做青绿->墨绿渐变, 一眼能看出方向和长短。
        nb = len(self.env.body)
        for i, (x, y) in enumerate(self.env.body):
            x0, y0 = ox + x * cell, oy + y * cell
            fill = theme.HEAD if i == 0 else theme.body_color(i, nb)
            c.create_rectangle(x0 + 1, y0 + 1, x0 + cell - 1, y0 + cell - 1, fill=fill,
                               width=0, tags="dyn")
        # 蛇头朝向: 在头格内画一个朝行进方向的瞳孔。只画一个点而不是两只眼睛,
        # 是因为格子最小只有 4px, 两只眼睛会糊成一团。
        hx, hy = self.env.body[0]
        ex, ey = theme.head_eye_offset(self.env.dir)
        cx = ox + hx * cell + cell / 2 + ex * cell
        cy = oy + hy * cell + cell / 2 + ey * cell
        r_pupil = max(1.0, cell * 0.14)
        c.create_oval(cx - r_pupil, cy - r_pupil, cx + r_pupil, cy + r_pupil,
                      fill=theme.HEAD_EYE, width=0, tags="dyn")

        # HUD 用界面的总步数算 ε, 和 step_once 里选动作用的是同一个输入, 显示才可信。
        # 近 50 局均分 / 近 100 次更新的 loss 均值: 窗口太小看不出趋势, 太大反应迟钝。
        eps = 0.0 if self.greedy else self.agent.epsilon(self.total_steps)
        avg50 = float(np.mean(self.scores[-50:])) if self.scores else 0.0
        # 还没攒够 batch 时 loss 留 nan 显示成 "nan", 比印个 0.0000 假装收敛更诚实
        loss = float(np.mean(self.loss_hist[-100:])) if self.loss_hist else float("nan")
        # 三种状态互斥, 优先级 暂停 > 训练 > 只观察; 冻结训练时仍会继续走棋, 只是不更新网络
        state = "暂停" if self.paused else ("训练中" if self.train_on else "只观察")
        self.hud.config(
            text=(f"{state}   得分 {self.env.score}  长度 {len(self.env.body)}  "
                  f"本局 {self.env.steps} 步   总步数 {self.total_steps:,}   回合 {self.episodes}   "
                  f"ε {eps:.3f}   近50局均 {avg50:.1f}   最高 {self.best}\n"
                  f"loss {loss:.4f}   Q均值 {self.last_q:.2f}   上局死因 {self.last_death}   "
                  f"{('不限速' if self.spf == 0 else f'速度 {self.spf} 步/帧')} ≈ {self.sps:.0f} 步/秒   回合/分 {self.epm:.1f}   "
                  f"({self.agent.policy.upper()} {self.env.obs_shape} {self.agent.backend}"
                  f"{'/' + self.agent.online.device_name if self.agent.backend == 'torch' else ''})")
        )

    def draw_chart(self):
        # 子窗口可能已被用户关掉, canvas 随之失效: 先判存在再画, 否则每秒都会抛 TclError 刷屏
        cv = getattr(self, "chart_canvas", None)
        if cv is None or not cv.winfo_exists():
            return
        w, h = max(120, cv.winfo_width()), max(100, cv.winfo_height())
        # 边距: 左 52 给纵轴刻度文字, 下 26 给时间轴留白, 上 22 放标题行, 右 14 只是呼吸位
        pad_l, pad_b, pad_t, pad_r = 52, 26, 22, 14
        # 只取尾部 CHART_EPISODES 局: 全量遍历会让每次重绘变慢, 400 局也足够看出趋势
        data = self.scores[-CHART_EPISODES:]
        # 固定量程: 0~255, 刻度按 64 等分 (255/4 取整), 任何一次训练都能摆在同一张图上比较。
        # 自适应:  上界 = 数据最大值向上取整到 8 的倍数 (至少 8), 用来看早期几分的变化。
        if self.chart_fixed:
            ymax, ticks = BEST_CAP, [0, 64, 128, 192, BEST_CAP]
        else:
            ymax = max(8, int(np.ceil((max(data) if data else 1) / 8.0) * 8))
            ticks = [int(ymax * f) for f in (0, 0.25, 0.5, 0.75, 1.0)]
        cv.delete("all")
        cv.create_rectangle(pad_l, pad_t, w - pad_r, h - pad_b, outline="#2a3140")
        for val in ticks:
            # 屏幕 y 轴向下为正, 值大的要画在上方, 所以一律是 (h - pad_b) 减去高度, 写成加就反了
            y = h - pad_b - (h - pad_b - pad_t) * val / ymax
            cv.create_line(pad_l, y, w - pad_r, y, fill="#1c2230")
            cv.create_text(pad_l - 8, y, anchor="e", text=str(val), fill="#5e6a7a", font=("Consolas", 8))
        if len(data) > 1:
            span = w - pad_r - pad_l
            pts = []
            for i, s in enumerate(data):
                x = pad_l + span * i / (len(data) - 1)
                y = h - pad_b - (h - pad_b - pad_t) * min(s, ymax) / ymax
                pts.extend([x, y])
            # 单局折线用 1px: 数据密的时候细线才不会糊成色块
            cv.create_line(*pts, fill="#3a86e0", width=1)
            # 20 局滑动均值 (橙线, 2px 加粗): 单局抖得太厉害, 均值线才是"有没有在学"的依据。
            # 前几点窗口不满时按已有的平均, 免得开头留一段空白。
            k = 20
            avg = [float(np.mean(data[max(0, i - k + 1):i + 1])) for i in range(len(data))]
            pts = []
            for i, s in enumerate(avg):
                x = pad_l + span * i / (len(avg) - 1)
                y = h - pad_b - (h - pad_b - pad_t) * min(s, ymax) / ymax
                pts.extend([x, y])
            cv.create_line(*pts, fill="#f0a03c", width=2)
        cur = data[-1] if data else 0
        mode = "纵轴 0~255" if self.chart_fixed else "纵轴自适应 (按 Y 切换)"
        cv.create_text(pad_l, pad_t - 10, anchor="w",
                       text=f"每局得分（最近 {len(data)} 局）  最高 {self.best}  当前 {cur}   {mode}",
                       fill="#9aa4b2", font=("Consolas", 9))
        cv.create_text(w - pad_r, pad_t - 10, anchor="e", text="橙=20局均值  蓝=单局",
                       fill="#7f8a99", font=("Consolas", 9))

    def draw_deaths(self):
        cv = getattr(self, "death_canvas", None)
        if cv is None or not cv.winfo_exists():
            return
        w, h = max(220, cv.winfo_width()), max(160, cv.winfo_height())
        cv.delete("all")
        # total 兜底 max(1, ...): 一局都没跑完时避免除零, 占比显示成 0.0%
        total = max(1, sum(self.deaths.values()))
        rows = [("撞墙", "wall"), ("撞自己", "self"), ("吃毒果缩死", "poison_shrink"),
                ("超时截断", "trunc"), ("通关", "win")]
        # 各列 x 按窗口宽度百分比取, 于是窗口拉宽时表头、条形、数字仍然对齐 (固定像素会错位)
        x_label, x_bar, x_bar_end, x_num, x_pct = 12, w * 0.30, w * 0.58, w * 0.66, w * 0.84
        cv.create_text(x_label, 12, anchor="nw", text="死因", fill="#7f8a99", font=("Consolas", 9))
        cv.create_text(x_num, 12, anchor="nw", text="次数", fill="#7f8a99", font=("Consolas", 9))
        cv.create_text(x_pct, 12, anchor="nw", text="占比", fill="#7f8a99", font=("Consolas", 9))
        # 条形长度按"最多的那种死因"归一, 而不是按总局数: 否则早期全是撞墙, 其余几条短到看不见
        bar_max = max(1, max(self.deaths.values()))
        y = 34
        for i, (label, key) in enumerate(rows):
            n = self.deaths.get(key, 0)
            if i % 2 == 0:
                cv.create_rectangle(6, y - 3, w - 6, y + 17, fill="#151a22", width=0)
            cv.create_text(x_label, y, anchor="nw", text=label, fill="#e6e6e6", font=("Consolas", 10))
            bw = (x_bar_end - x_bar) * (n / bar_max)
            if bw > 0:
                cv.create_rectangle(x_bar, y + 1, x_bar + bw, y + 13,
                                    fill="#4caf72" if key == "win" else "#3a86e0", width=0)
            cv.create_text(x_num, y, anchor="nw", text=str(n), fill="#e6e6e6", font=("Consolas", 10))
            cv.create_text(x_pct, y, anchor="nw", text=f"{n / total:.1%}", fill="#9aa4b2",
                           font=("Consolas", 10))
            y += 26   # 行高 26px: 够放 10 号字体再加一点行距
        cv.create_text(x_label, y + 8, anchor="nw", text=f"共 {total} 局", fill="#7f8a99",
                       font=("Consolas", 9))
        cv.create_text(x_label, y + 26, anchor="nw",
                       text=f"平均得分 {(np.mean(self.scores) if self.scores else 0):.1f}   最高 {self.best}",
                       fill="#7f8a99", font=("Consolas", 9))


def main():
    args = to_argparse()
    # --selftest 是"跑几步验证程序没坏", 绝不能碰真实存档:
    # 之前它沿用默认 --out=runs/live, 退出时保存, 直接把一份 15 万步的模型覆盖成了 12 步的空壳。
    if getattr(args, "selftest", 0):
        args.out = os.path.join("runs", "_selftest")
        print(f"[自检] 存档目录临时改为 {args.out}（不会覆盖 runs/live）")
    # --fast: 只在用户没显式指定时才覆盖
    d = getattr(args, "_defaults", {})
    if getattr(args, "fast", False):
        if getattr(args, "train_every", 1) == d.get("train_every", 1):
            args.train_every = 4
        if getattr(args, "threads", 0) == 0:
            args.threads = min(8, os.cpu_count() or 4)
        # 实测: te=4 时把网络从 16/64/32+fc256 缩到 8/32/16+fc128 只快 2% (83 vs 85 步/秒),
        # 瓶颈已经不在算子而在每步的固定开销 —— 所以不再偷偷缩小网络, 白丢容量。
        print(f"[提速] 每 {args.train_every} 步更新一次，torch 线程 {getattr(args, 'threads', 0)}")
    root = tk.Tk()
    app = LiveTrainer(root, args)
    if args.selftest:
        # 打包验证用: 不进事件循环, 跑 N 步并画一帧就退出
        root.update()
        for _ in range(args.selftest):
            app.step_once()
        app.draw()
        app.draw_chart()
        app.draw_deaths()
        root.update()
        print(f"[自检] 通过：步数={app.total_steps} 回合={app.episodes} "
              f"策略={app.agent.policy} 后端={app.agent.backend}", flush=True)
        app.on_close()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
