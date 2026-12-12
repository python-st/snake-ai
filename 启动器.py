"""图形化启动器：一个全中文窗口，用来配置并启动训练，不必敲命令行。

它有意做薄：不实现训练逻辑，只把参数拼成 train.py / watch_train.py 的命令行，
起一个子进程并把输出实时显示在下方。这样"窗口里做的"和"命令行做的"永远是同一件事——
拼出来的完整命令会打在日志第一行，参数对不上能立刻看见。
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable   # 用当前解释器: 换个 python 或打包后也不会指错


class 启动器:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("贪吃蛇 Double-DQN 训练启动器")
        root.geometry("1000x760")
        self.proc: subprocess.Popen | None = None
        self.q: queue.Queue[str] = queue.Queue()
        self.变量: dict[str, tk.StringVar] = {}
        self._行 = 0            # 自动行号: 手写 row=12 极易在插入控件时错位
        self._build()
        self._pump()

    # ------------------------------------------------------------ 布局小工具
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
        self.__dict__[名称] = v
        ttk.Checkbutton(左, text=文本, variable=v).grid(row=r, column=0, columnspan=3, sticky="w")

    # ------------------------------------------------------------ 界面
    def _build(self):
        左 = ttk.Frame(self.root, padding=10)
        左.pack(side="left", fill="y")
        右 = ttk.Frame(self.root, padding=10)
        右.pack(side="right", fill="both", expand=True)

        self._分隔(左, "网络")
        r = self._下一行()
        策略v = self._注册("policy", "cnn_gru")
        ttk.Label(左, text="策略").grid(row=r, column=0, sticky="w")
        ttk.Combobox(左, textvariable=策略v, width=14, state="readonly",
                     values=("mlp", "cnn", "cnn3", "cnn_gru")).grid(row=r, column=1, sticky="w")
        self.策略 = 策略v

        self._输入(左, "总步数", "steps", "150000", "越大越好")
        self._输入(左, "学习率", "lr", "3e-4", "实测最优，别乱调")
        self._输入(左, "探索退火步数", "eps_decay", "40000", "太小会只学会撞墙")
        self._输入(左, "批大小", "batch_size", "64")
        self._输入(左, "目标网络同步", "target_sync", "500", "每多少步同步一次")
        self._输入(左, "GRU 维度", "gru", "256", "仅 CNN+GRU")
        self._输入(左, "卷积第一层", "c1", "16")
        self._输入(左, "卷积第二层", "c2", "64")
        self._输入(左, "卷积第三层", "c3", "32")
        self._输入(左, "全连接宽度", "fc", "256")
        self._输入(左, "日志间隔(步)", "log_every", "2000", "每隔多少步打一行")
        self._输入(左, "评估间隔(步)", "eval_every", "10000")
        self._输入(左, "每次评估局数", "eval_episodes", "20")

        self._分隔(左, "奖励")
        self._输入(左, "吃到果子", "r_food", "8.0")
        self._输入(左, "长度突破纪录", "r_record", "8.0")
        self._输入(左, "撞墙死亡", "r_death", "-3.0")
        self._输入(左, "撞自己死亡", "r_death_self", "-5.0")
        self._输入(左, "吃到毒果", "r_poison", "-3.0")
        self._输入(左, "离果子近(每步)", "r_proximity", "0.02", "0 = 关闭")

        self._分隔(左)
        self._勾选(左, "提速（每 4 步更新一次 + 8 线程）", "快速", True)
        self._勾选(左, "记录 TensorBoard 曲线", "TB", True)
        self._勾选(左, "从已有存档继续训练", "续训", False)

        r = self._下一行()
        ttk.Label(左, text="输出目录").grid(row=r, column=0, sticky="w")
        self.out = self._注册("out", os.path.join("runs", "launcher"))
        ttk.Entry(左, textvariable=self.out, width=16).grid(row=r, column=1, sticky="w")
        ttk.Button(左, text="浏览…", command=self._pick_dir).grid(row=r, column=2, sticky="w")

        r = self._下一行()
        按钮区 = ttk.Frame(左)
        按钮区.grid(row=r, column=0, columnspan=3, sticky="w", pady=(12, 0))
        ttk.Button(按钮区, text="开始训练", command=self.开始).pack(side="left")
        ttk.Button(按钮区, text="停止", command=self.停止).pack(side="left", padx=4)
        ttk.Button(按钮区, text="打开界面训练", command=self.打开界面).pack(side="left", padx=4)
        ttk.Button(按钮区, text="打开输出目录", command=self._open_dir).pack(side="left")

        r = self._下一行()
        第二行 = ttk.Frame(左)
        第二行.grid(row=r, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Button(第二行, text="看曲线（TensorBoard）", command=self._开曲线).pack(side="left")
        ttk.Button(第二行, text="清空日志", command=lambda: self.日志.delete("1.0", "end")).pack(side="left", padx=4)

        r = self._下一行()
        self.状态 = tk.StringVar(value="就绪：点“开始训练”即可")
        ttk.Label(左, textvariable=self.状态, foreground="#0a7").grid(
            row=r, column=0, columnspan=3, sticky="w", pady=(10, 0))

        ttk.Label(右, text="训练日志（与命令行输出完全一致）",
                  font=("微软雅黑", 11, "bold")).pack(anchor="w")
        self.日志 = tk.Text(右, wrap="none", bg="#14161a", fg="#d8dee9", insertbackground="#d8dee9",
                           font=("Consolas", 10))
        self.日志.pack(fill="both", expand=True)

    # ------------------------------------------------------------ 组装命令
    def _命令(self) -> list[str]:
        v = {k: s.get().strip() for k, s in self.变量.items()}
        策略 = v["policy"]
        cmd = [PY, "train.py", "--policy", 策略,
               "--steps", v["steps"], "--lr", v["lr"], "--eps-decay", v["eps_decay"],
               "--batch-size", v["batch_size"], "--target-sync", v["target_sync"],
               "--gru", v["gru"], "--c1", v["c1"], "--c2", v["c2"], "--c3", v["c3"], "--fc", v["fc"],
               "--log-every", v["log_every"], "--eval-every", v["eval_every"],
               "--eval-episodes", v["eval_episodes"],
               "--r-food", v["r_food"], "--r-record", v["r_record"], "--r-death", v["r_death"],
               "--r-death-self", v["r_death_self"], "--r-poison", v["r_poison"],
               "--r-proximity", v["r_proximity"],
               "--out", v["out"] or os.path.join("runs", "launcher")]
        cmd += ["--backend", "numpy"] if 策略 == "mlp" else ["--backend", "torch", "--device", "cpu"]
        if self.快速.get():
            cmd.append("--fast")
        if self.TB.get():
            cmd.append("--tb")
        if self.续训.get():
            cmd.append("--resume")
        return cmd

    # ------------------------------------------------------------ 动作
    def 开始(self):
        if self.proc and self.proc.poll() is None:
            messagebox.showinfo("正在训练", "已经有训练进程在跑，先点“停止”。")
            return
        cmd = self._命令()
        self._写("$ " + " ".join(cmd) + "\n")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        try:
            self.proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, env=env, text=True,
                                         encoding="utf-8", errors="replace", bufsize=1)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("启动失败", str(exc))
            return
        self.状态.set("训练中…（关掉本窗口会一起停）")
        threading.Thread(target=self._读输出, args=(self.proc,), daemon=True).start()

    def 停止(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self._写("\n[已请求停止]\n")
            self.状态.set("正在停止…")
        else:
            self.状态.set("当前没有在训练")

    def 打开界面(self):
        if self.proc and self.proc.poll() is None:
            messagebox.showinfo("正在训练", "先点“停止”再开界面训练，否则两个进程抢 CPU。")
            return
        cmd = [PY, "watch_train.py", "--policy", self.策略.get(),
               "--gru", self.变量["gru"].get(), "--r-proximity", self.变量["r_proximity"].get(),
               "--speed", "1"]
        if self.策略.get() != "mlp":
            cmd += ["--backend", "torch", "--device", "cpu"]
        if self.快速.get():
            cmd.append("--fast")
        subprocess.Popen(cmd, cwd=HERE)
        self.状态.set("已打开界面训练窗口")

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
            self.状态.set(f"训练已结束（退出码 {self.proc.returncode}）")
            self.proc = None
        self.root.after(80, self._pump)

    # ------------------------------------------------------------ 杂项
    def _pick_dir(self):
        d = filedialog.askdirectory(initialdir=HERE)
        if d:
            self.out.set(os.path.relpath(d, HERE))

    def _open_dir(self):
        p = os.path.join(HERE, self.out.get().strip() or os.path.join("runs", "launcher"))
        os.makedirs(p, exist_ok=True)
        os.startfile(p)  # noqa: S606  Windows 专用: 打开资源管理器

    def _开曲线(self):
        d = os.path.join(HERE, self.out.get().strip(), "tb")
        if not os.path.isdir(d):
            messagebox.showinfo("没有曲线", "这个目录里还没有曲线数据。\n请勾选“记录 TensorBoard 曲线”再训练。")
            return
        subprocess.Popen([PY, "-m", "tensorboard.main", "--logdir", d], cwd=HERE)
        self.状态.set("已启动 TensorBoard：浏览器打开 http://localhost:6006")


def main():
    root = tk.Tk()
    启动器(root)
    root.mainloop()


if __name__ == "__main__":
    main()
