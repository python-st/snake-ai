"""打包用统一入口: 一个 exe 覆盖 训练可视化 / 观看回放 / 导出 GIF。

用法:
  snake_ai.exe                 # 默认 = 训练可视化 (watch_train)
  snake_ai.exe watch --policy cnn3
  snake_ai.exe play --model runs/live/live.npz
  snake_ai.exe render --model runs/live/live.npz --out runs/demo.gif

注意: 打包版默认用 NumPy 后端 (纯 CPU)。要用 torch/GPU, 请从源码运行并加 --backend torch。
"""

from __future__ import annotations

import sys


def _fix_console_encoding() -> None:
    """Windows 控制台默认 GBK, 中文会乱码; 打包后 stdout 也可能是 None。"""
    for stream in ("stdout", "stderr"):
        s = getattr(sys, stream, None)
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def main() -> int:
    _fix_console_encoding()
    argv = sys.argv[1:]
    mode = "watch"
    if argv and not argv[0].startswith("-"):
        mode = argv.pop(0)

    if mode == "watch":
        import watch_train

        sys.argv = [sys.argv[0]] + argv
        watch_train.main()
    elif mode == "play":
        import play

        sys.argv = [sys.argv[0]] + argv
        play.main()
    elif mode == "render":
        import render

        sys.argv = [sys.argv[0]] + argv
        render.main()
    else:
        print(f"未知模式: {mode} (可用: watch / play / render)")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
