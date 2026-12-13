"""长跑守护: 训练进程挂了就自动 --resume 接着跑; 跑满预算正常退出就停。

用法:
    python watchdog.py --run A        # A = BFS 预训练 + 长跑微调 (当前方案)
    python watchdog.py --run B        # B = 完全从零学 (对照, 本次不跑)

为什么需要它: 2~3 天的训练里任何一次崩溃都不该让进度停摆。train.py 的 last.npz 是原子写,
--resume 冷启动最多回退一个 --save-every (这里 10 万步, 约 30 分钟)。

日志编码: 用 UTF-16LE + BOM, 与 Tee-Object 写出来的一致, 这样 PowerShell 的 Get-Content
不用加 -Encoding 就能正确显示中文。
"""

from __future__ import annotations

import argparse
import codecs
import datetime
import os
import subprocess
import sys
import time


def append_utf16(path: str, text: str) -> None:
    """按 UTF-16LE 追加一行; 文件不存在/为空时先写 BOM (保证 Get-Content 自动识别编码)。"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "ab") as f:
        if new:
            f.write(codecs.BOM_UTF16_LE)
        f.write((text + "\n").encode("utf-16-le"))


def stamp() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def main() -> None:
    ap = argparse.ArgumentParser(description="训练守护: 崩溃自动 --resume 续跑")
    ap.add_argument("--run", required=True, choices=["A", "B"])
    # 下面两个只给调试用: 正式长跑用默认值 (runs/big_X, 1500 万步)
    ap.add_argument("--out", default=None, help="输出目录(默认 runs/big_<run>)")
    ap.add_argument("--steps", type=int, default=15_000_000, help="本次总环境步数")
    # 巡检要中途调学习率时不用改脚本: 重新拉起时传 --lr 5e-5 即可 (会从 last.npz 续, 不丢数据)
    ap.add_argument("--lr", type=float, default=1e-4, help="本轮起始学习率")
    ap.add_argument("--lr-final", type=float, default=1e-5, help="退火终点")
    args = ap.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    out = args.out or f"runs/big_{args.run}"
    tag = out.replace("\\", "/").split("/")[-1]      # 日志文件名跟着输出目录走, 调试跑不会污染正式日志
    out_abs = os.path.join(root, out)
    log = os.path.join(root, "runs", f"{tag}.log")
    sup = os.path.join(root, "runs", f"{tag}.supervisor.log")
    os.makedirs(out_abs, exist_ok=True)

    # 两臂共享的配置: cnn_gru 701k 参数, 每 4 步更新一次, 4 线程 (实测 4 线程最快)
    cmd = [
        sys.executable, "train.py",
        "--policy", "cnn_gru", "--backend", "torch", "--device", "cpu",
        "--c1", "16", "--c2", "64", "--c3", "32", "--fc", "256", "--gru", "256",
        "--train-every", "4", "--threads", "4",
        "--eps-decay", "60000", "--r-proximity", "0.02", "--r-scale", "1.0",
        "--steps", str(args.steps),
        # 评估局数从 20 提到 40: 20 局均值的噪声大到会把"变好"误判成"变差"
        # (实测 400k 训练期 20 局 19.75, 同一权重 40 局 28.0), best.npz 的判据必须可靠。
        "--eval-every", "100000", "--eval-episodes", "40",
        "--log-every", "25000", "--save-every", "100000", "--seed", "1",
        "--out", out, "--resume",
    ]
    if args.run == "A":
        # A 从 kickstart 预训练权重起步 (runs/big_A 里已有 last.npz/best.npz)
        cmd += ["--lr", repr(args.lr), "--lr-final", repr(args.lr_final), "--lr-schedule", "cosine"]
    else:
        # B 从零开始; --resume 找不到 last.npz 时会自动当作从零
        cmd += ["--lr", "3e-4", "--lr-final", "1e-5", "--lr-schedule", "cosine"]

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"   # 中文日志不走 GBK, 免得写到一半编码错

    append_utf16(sup, f"[{stamp()}] 守护启动, 目录 {out}")
    attempt = 0
    tail: list[str] = []
    while True:
        attempt += 1
        append_utf16(sup, f"[{stamp()}] 第 {attempt} 次启动 train.py")
        # 逐行转发子进程输出: train.py 的日志行都带 flush=True, 所以这里能实时落盘
        # (整段 PIPE 攒到退出再写会让"看进度"失效, 长跑必须边跑边看)。
        with open(log, "ab") as f:
            if os.path.getsize(log) == 0:
                f.write(codecs.BOM_UTF16_LE)
            proc = subprocess.Popen(cmd, cwd=root, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, env=env)
            for raw in proc.stdout:  # type: ignore[union-attr]
                line = raw.decode("utf-8", errors="replace")
                f.write(line.encode("utf-16-le"))
                f.flush()
                tail.append(line.rstrip())
                tail = tail[-40:]
            code = proc.wait()
        append_utf16(sup, f"[{stamp()}] 退出码 {code}")
        if code == 0:
            append_utf16(sup, f"[{stamp()}] 正常跑完预算, 守护退出")
            break
        append_utf16(sup, f"[{stamp()}] 异常退出, 10 秒后 --resume 重试")
        # 崩溃时把最后 40 行日志也存一份到 supervisor 日志, 方便事后定位
        append_utf16(sup, "\n".join(tail))
        time.sleep(10)


if __name__ == "__main__":
    main()
