"""图形化启动器：一个全中文窗口，配置并启动训练。

两种训练方式可以随时互相切换，进度不丢：
  · 开始训练（界面）  -> watch_train.py, 开棋盘/曲线/死因三个窗口
  · 后台训练          -> train.py, 无界面全速跑, 日志实时显示在这里
切换时先把存档在 live.npz(界面) 与 last.npz(后台) 之间同步一次, 所以另一侧能接着上次的权重继续。

启动器本身不实现训练逻辑: 只把参数拼成命令行起子进程, 并把完整命令打在日志第一行。
这样"窗口里做的"和"命令行做的"永远是同一件事。
"""

from __future__ import annotations

import os
import queue
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable   # 用当前解释器: 换 python 或打包后也不会指错


class 启动器:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("贪吃蛇 Double-DQN 训练启动器")
        root.geometry("1000x780")
        self.proc: subprocess.Popen | None = None
        self.mode: str | None = None        # None / "gui" / "headless"
        self.q: queue.Queue[str] = queue.Queue()
        self.变量: dict[str, tk.StringVar] = {}
        self._行 = 0
        self._build()
        self._pump()

    # ------------------------------------------------------------ 布局
    def _下一行(self) -> int:
        self._行 += 1
        return self._行

    def _注册(self, 名称: str, 默认: str) -> tk.StringVar:
        v = tk.StringVar(value=默认)
        self.变量[名称] = v
        return v

    def _输入(self, 左, 标签: str, 名称: str, 默认: str, 提示: str = ""):
        r = self._下一行()
        ttk.Label(左, text=标签).grid(row=r, column=0, sticky="w")
        ttk.Entry(左, textvariable=self._注册(名称, 默认), width=16).grid(row=r, column=1, sticky="w")
        if 提示:
            ttk.Label(左, text=提示, foreground="#666").grid(row=r, column=2, sticky="w", padx=4)

    def _分隔(self, 左, 标题: str | None = None):
        r = self._下一行()
        if 标题:
            ttk.Label(左, text=标题, font=("微软雅黑", 11, "bold")).grid(row=r, column=0, columnspan=3, sticky="w")
        else:
            ttk.Separator(左).grid(row=r, column=0, columnspan=3, sticky="ew", pady=8)

    def _勾选(self, 左, 文本: str, 名称: str, 默认: bool):
        r = self._下一行()
        v = tk.BooleanVar(value=默认)
        setattr(self, 名称, v)
        ttk.Checkbutton(左, text=文本, variable=v).grid(row=r, column=0, columnspan=3, sticky="w")

    def _build(self):
        左 = ttk.Frame(self.root, padding=10)
        左.pack(side="left", fill="y")
        右 = ttk.Frame(self.root, padding=10)
        右.pack(side="right", fill="both", expand=True)

        self._分隔(左, "网络")
        r = self._下一行()
        ttk.Label(左, text="策略").grid(row=r, column=0, sticky="w")
        self.策略 = self._注册("policy", "cnn_gru")
        ttk.Combobox(左, textvariable=self.策略, width=14, state="readonly",
                     values=("mlp", "cnn", "cnn3", "cnn_gru")).grid(row=r, column=1, sticky="w")

        self._输入(左, "总步数", "steps", "150000", "越大越好")
        self._输入(左, "学习率", "lr", "3e-4", "实测最优")
        self._输入(左, "探索退火步数", "eps_decay", "40000", "太小只学会撞墙")
        self._输入(左, "批大小", "batch_size", "64")
        self._输入(左, "目标网络同步", "target_sync", "500")
        self._输入(左, "GRU 维度", "gru", "256", "仅 CNN+GRU")
        self._输入(左, "卷积第一层", "c1", "16")
        self._输入(左, "卷积第二层", "c2", "64")
        self._输入(左, "卷积第三层", "c3", "32")
        self._输入(左, "全连接宽度", "fc", "256")
        self._输入(左, "日志间隔(步)", "log_every", "2000")
        self._输入(左, "评估间隔(步)", "eval_every", "10000")
        self._输入(左, "每次评估局数", "eval_episodes", "20")

        self._分隔(左, "奖励")
        self._输入(左, "吃到果子", "r_food", "8.0")
        self._输入(左, "长度突破纪录", "r_record", "8.0")
        self._输入(左, "撞墙死亡", "r_death", "-3.0")
        self._输入(左, "撞自己死亡", "r_death_self", "-5.0")
        self._输入(左, "吃到毒果", "r_poison", "-3.0")
        self._输入(左, "离果子近(每步)", "r_proximity", "0.02", "0 = 关闭")
        self._输入(左, "奖励缩放", "r_scale", "1.0", "1.0 = 实测最好(6.9)；0.1 更稳但学得慢")

        self._分隔(左)
        self._勾选(左, "提速（每 4 步更新一次 + 8 线程）", "快速", True)
        self._勾选(左, "记录 TensorBoard 曲线", "TB", True)

        r = self._下一行()
        ttk.Label(左, text="输出目录").grid(row=r, column=0, sticky="w")
        self.out = self._注册("out", os.path.join("runs", "main"))
        ttk.Entry(左, textvariable=self.out, width=16).grid(row=r, column=1, sticky="w")
        ttk.Button(左, text="浏览…", command=self._pick_dir).grid(row=r, column=2, sticky="w")

        r = self._下一行()
        按钮区 = ttk.Frame(左)
        按钮区.grid(row=r, column=0, columnspan=3, sticky="w", pady=(12, 0))
        ttk.Button(按钮区, text="开始训练（界面）", command=self.开始训练).pack(side="left")
        ttk.Button(按钮区, text="后台训练", command=self.后台训练).pack(side="left", padx=4)
        ttk.Button(按钮区, text="停止", command=self.停止).pack(side="left")

        r = self._下一行()
        第二行 = ttk.Frame(左)
        第二行.grid(row=r, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Button(第二行, text="看曲线（TensorBoard）", command=self._开曲线).pack(side="left")
        ttk.Button(第二行, text="打开输出目录", command=self._open_dir).pack(side="left", padx=4)
        ttk.Button(第二行, text="清空日志", command=lambda: self.日志.delete("1.0", "end")).pack(side="left")

        r = self._下一行()
        self.状态 = tk.StringVar(value="就绪：点「开始训练（界面）」或「后台训练」")
        ttk.Label(左, textvariable=self.状态, foreground="#0a7").grid(
            row=r, column=0, columnspan=3, sticky="w", pady=(10, 0))

        ttk.Label(右, text="训练日志（与命令行输出完全一致）",
                  font=("微软雅黑", 11, "bold")).pack(anchor="w")
        self.日志 = tk.Text(右, wrap="none", bg="#14161a", fg="#d8dee9", insertbackground="#d8dee9",
                           font=("Consolas", 10))
        self.日志.pack(fill="both", expand=True)

    # ------------------------------------------------------------ 命令行
    def _公共参数(self) -> list[str]:
        v = {k: s.get().strip() for k, s in self.变量.items()}
        cmd = ["--policy", v["policy"], "--gru", v["gru"], "--c1", v["c1"], "--c2", v["c2"],
               "--c3", v["c3"], "--fc", v["fc"],
               "--r-food", v["r_food"], "--r-record", v["r_record"], "--r-death", v["r_death"],
               "--r-death-self", v["r_death_self"], "--r-poison", v["r_poison"],
               "--r-proximity", v["r_proximity"], "--r-scale", v["r_scale"],
               "--out", v["out"] or os.path.join("runs", "main")]
        cmd += ["--backend", "numpy"] if v["policy"] == "mlp" else ["--backend", "torch", "--device", "cpu"]
        return cmd

    def _界面命令(self) -> list[str]:
        cmd = [PY, "watch_train.py"] + self._公共参数()
        if self.快速.get():
            cmd.append("--fast")
        return cmd

    def _后台命令(self) -> list[str]:
        v = {k: s.get().strip() for k, s in self.变量.items()}
        cmd = [PY, "train.py"] + self._公共参数() + [
            "--steps", v["steps"], "--lr", v["lr"], "--eps-decay", v["eps_decay"],
            "--batch-size", v["batch_size"], "--target-sync", v["target_sync"],
            "--log-every", v["log_every"], "--eval-every", v["eval_every"],
            "--eval-episodes", v["eval_episodes"],
            "--resume",   # 切换过来时接着上次练; 没有存档会自动从零开始
        ]
        if self.快速.get():
            cmd += ["--fast", "--train-every", "4"]
        if self.TB.get():
            cmd.append("--tb")
        return cmd

    # 供验收使用的别名
    def _命令(self) -> list[str]:
        return self._后台命令()

    # ------------------------------------------------------------ 存档同步
    def _输出目录(self) -> str:
        return os.path.join(HERE, self.out.get().strip() or os.path.join("runs", "main"))

    def _同步存档(self, 目标模式: str):
        """让另一种训练方式能"接着上次" —— 两侧的存档文件名不同, 必须显式搬一次。"""
        d = self._输出目录()
        os.makedirs(d, exist_ok=True)
        live, last = os.path.join(d, "live.npz"), os.path.join(d, "last.npz")
        if 目标模式 == "headless" and os.path.exists(live) and (
                not os.path.exists(last) or os.path.getmtime(live) > os.path.getmtime(last)):
            shutil.copy2(live, last)
            self._写("[切换] 界面训练的权重已同步给后台：live.npz -> last.npz\n")
        elif 目标模式 == "gui" and os.path.exists(last) and (
                not os.path.exists(live) or os.path.getmtime(last) > os.path.getmtime(live)):
            shutil.copy2(last, live)
            self._写("[切换] 后台训练的权重已同步给界面：last.npz -> live.npz"
                     "（回合数/探索率以 state.json 为准，可能略有回退）\n")

    # ------------------------------------------------------------ 启停
    def 开始训练(self):
        self._启动("gui")

    def 后台训练(self):
        self._启动("headless")

    def _启动(self, 模式: str):
        名称 = {"gui": "界面训练", "headless": "后台训练"}[模式]
        if self.proc and self.proc.poll() is None:
            if self.mode == 模式:
                messagebox.showinfo("已经在跑", f"「{名称}」正在运行，先点「停止」再重新开始。")
                return
            原名 = {"gui": "界面训练", "headless": "后台训练"}[self.mode or "gui"]
            if not messagebox.askyesno("切换训练方式",
                                       f"当前在跑「{原名}」，要切到「{名称}」吗？\n\n"
                                       "会先停止当前训练并同步存档，进度不丢。"):
                return
            self._停止进程()
        self._同步存档(模式)

        cmd = self._界面命令() if 模式 == "gui" else self._后台命令()
        self._写("$ " + " ".join(cmd) + "\n")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        try:
            self.proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, env=env, text=True,
                                         encoding="utf-8", errors="replace", bufsize=1)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("启动失败", str(exc))
            return
        self.mode = 模式
        self.状态.set(f"{名称}进行中…（要换成另一种，直接点另一个按钮）")
        threading.Thread(target=self._读输出, args=(self.proc,), daemon=True).start()

    def _停止进程(self):
        p = self.proc
        if p is None or p.poll() is not None:
            return
        if self.mode == "gui":
            # 界面训练用温和关闭: taskkill 不带 /F 会发 WM_CLOSE, 触发它自己的 on_close 保存
            subprocess.run(["taskkill", "/PID", str(p.pid)], capture_output=True)
            try:
                p.wait(timeout=12)
            except Exception:  # noqa: BLE001
                p.terminate()
        else:
            p.terminate()   # 无界面: 存档是原子写, 直接终止不会留下半个文件
        self._写("[停止] 已停止当前训练\n")
        self.proc = None

    def 停止(self):
        if self.proc and self.proc.poll() is None:
            self._停止进程()
            self.状态.set("已停止")
        else:
            self.状态.set("当前没有在训练")

    # ------------------------------------------------------------ 日志
    def _读输出(self, proc: subprocess.Popen):
        for line in proc.stdout:
            self.q.put(line)
        proc.wait()
        self.q.put(f"\n[进程结束，退出码 {proc.returncode}]\n")

    def _写(self, text: str):
        self.日志.insert("end", text)
        self.日志.see("end")

    def _pump(self):
        try:
            while True:
                self._写(self.q.get_nowait())
        except queue.Empty:
            pass
        if self.proc is not None and self.proc.poll() is not None:
            名称 = {"gui": "界面训练", "headless": "后台训练"}.get(self.mode or "", "训练")
            self.状态.set(f"{名称}已结束（退出码 {self.proc.returncode}）")
            self.proc = None
            self.mode = None
        self.root.after(80, self._pump)

    # ------------------------------------------------------------ 杂项
    def _pick_dir(self):
        d = filedialog.askdirectory(initialdir=HERE)
        if d:
            self.out.set(os.path.relpath(d, HERE))

    def _open_dir(self):
        p = self._输出目录()
        os.makedirs(p, exist_ok=True)
        os.startfile(p)  # noqa: S606

    def _开曲线(self):
        d = os.path.join(self._输出目录(), "tb")
        if not os.path.isdir(d):
            messagebox.showinfo("没有曲线", "这个目录里还没有曲线数据。\n请勾选「记录 TensorBoard 曲线」并至少跑一次后台训练。")
            return
        subprocess.Popen([PY, "-m", "tensorboard.main", "--logdir", d], cwd=HERE)
        self.状态.set("已启动 TensorBoard：浏览器打开 http://localhost:6006")


def main():
    root = tk.Tk()
    启动器(root)
    root.mainloop()


if __name__ == "__main__":
    main()
