"""一句话看某个 run 的进度: 步数/ETA/最佳评估/最近趋势/Q 是否在膨胀。

用法:
    python check_run.py runs/big_A
    python check_run.py runs/big_A --tail 12

只读 log.csv / *.log / config*.json, 不改任何东西。长跑时每几十万步跑一次即可。
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re


def load_rows(out: str) -> list[dict]:
    p = os.path.join(out, "log.csv")
    if not os.path.exists(p):
        return []
    with open(p, newline="", encoding="utf-8", errors="replace") as f:
        return [r for r in csv.DictReader(f) if r.get("step")]


def fnum(v, default=float("nan")) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def load_total(out: str) -> int:
    # 优先 config.resume.json (续训时写), 否则 config.json
    for name in ("config.resume.json", "config.json"):
        p = os.path.join(out, name)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                c = json.load(f)
            if c.get("total_steps"):
                return int(c["total_steps"])
    return 0


def read_log(out: str) -> str:
    """读 run 的 .log。日志是 UTF-16LE + BOM (Tee/watchdog 写的), 读不了就返回空串。"""
    logs = glob.glob(out + ".log")
    if not logs:
        return ""
    try:
        with open(logs[0], encoding="utf-16", errors="replace") as f:
            return f.read()
    except Exception:
        return ""


def last_sps(txt: str) -> float:
    """从日志里抓最后一条 'NN 步/秒'。"""
    m = re.findall(r"([\d.]+)\s*步/秒", txt)
    return float(m[-1]) if m else float("nan")


def last_step_in_log(txt: str) -> int:
    """日志里最新的步数 (log.csv 只在 log-every/eval 时落盘, 长跑时可能比日志落后一段)。"""
    m = re.findall(r"第\s*([\d,]+)\s*步", txt)
    return int(m[-1].replace(",", "")) if m else 0


def main() -> None:
    ap = argparse.ArgumentParser(description="看 run 进度")
    ap.add_argument("out", help="run 目录, 例如 runs/big_A")
    ap.add_argument("--tail", type=int, default=8, help="打印最近几行")
    args = ap.parse_args()

    rows = load_rows(args.out)
    if not rows:
        print(f"{args.out}: 还没有 log.csv (训练可能刚启动, 或还没到第一个 log-every)")
        return
    txt = read_log(args.out)
    step_csv = int(rows[-1]["step"])
    step_log = last_step_in_log(txt)
    last_step = max(step_csv, step_log)
    total = load_total(args.out)
    sps = last_sps(txt)

    print(f"== {args.out} ==")
    if total:
        pct = 100.0 * last_step / total
        eta = (total - last_step) / sps / 3600 if sps == sps and sps > 0 else float("nan")
        print(f"步数   {last_step:,} / {total:,}  ({pct:.1f}%)   "
              f"速度 {sps:.0f} 步/秒   剩余约 {eta:.1f} 小时")
        if step_log > step_csv:
            print(f"       (日志已到第 {step_log:,} 步; log.csv 写盘到 {step_csv:,}, 落后 "
                  f"{(step_log - step_csv) / max(sps, 1) / 60:.0f} 分钟)")
    else:
        print(f"步数   {last_step:,}   速度 {sps:.0f} 步/秒")

    evals = [(int(r["step"]), fnum(r["eval_score"])) for r in rows if r.get("eval_score")]
    evals = [(s, v) for s, v in evals if v == v]
    if evals:
        bs, bv = max(evals, key=lambda x: x[1])
        print(f"最佳   贪婪评估 {bv:.2f} @ 第 {bs:,} 步   (共 {len(evals)} 个评估点)")
        tail = evals[-3:]
        print("最近   " + " -> ".join(f"{v:.2f}(第{s // 1000}k步)" for s, v in tail))
        if len(tail) == 3:
            d = tail[-1][1] - tail[0][1]
            print(f"趋势   近 3 个评估点 {d:+.2f}   "
                  + ("在涨" if d > 0.3 else ("在跌" if d < -0.3 else "走平")))
        latest = evals[-1][1]
        # 只拿"最新一次"跟最佳比: 用最近几点的最小值会在曲线上升期误报 (早期低分被当成退步)
        if latest < bv * 0.8:
            print(f"⚠ 最新评估 {latest:.2f} 比最佳 {bv:.2f} 低 {(1 - latest / bv) * 100:.0f}%, "
                  f"值得考虑降 lr 或回滚到 best.npz")
        if len(evals) >= 3 and evals[-1][1] < evals[-2][1] < evals[-3][1]:
            print("⚠ 连续三个评估点下降")

    q = [fnum(r.get("mean_q")) for r in rows if r.get("mean_q")]
    q = [x for x in q if x == x]
    if len(q) >= 2:
        print(f"Q均值  {q[0]:.1f} -> {q[-1]:.1f}  ({q[-1] / max(q[0], 1e-9):.1f}×)")
        if evals:
            latest = evals[-1][1]
            best_v = max(v for _s, v in evals)
            if q[-1] > 3 * q[0] and latest >= best_v:
                print("说明   Q 涨了 3 倍以上, 但评估也在同步涨 -> 目前还算健康, 继续盯")
            elif q[-1] > 3 * q[0] and latest < best_v * 0.95:
                print("⚠ Q 涨了 3 倍以上而评估没跟上 = 价值膨胀, 不是真的变强")

    # 梯度范数突然比最近几轮高很多, 是训练要发散的早期信号 (裁剪阈值 10 会兜住, 但会拖慢学习)
    g = [fnum(r.get("grad_norm")) for r in rows if r.get("grad_norm")]
    g = [x for x in g if x == x]
    if len(g) >= 6:
        recent_med = sorted(g[-6:-1])[2]
        if g[-1] > 3 * max(recent_med, 1e-9):
            print(f"⚠ 梯度范数突增 {g[-1]:.1f} (最近中位 {recent_med:.1f}), 盯一下下一步是否回落")

    print(f"\n最近 {args.tail} 行:")
    print(f"{'步数':>10}  {'训练均分':>8}  {'损失':>8}  {'梯度':>7}  {'Q均值':>8}  {'评估':>6}")
    for r in rows[-args.tail:]:
        print(f"{int(r['step']):>10,}  {r.get('train_score', ''):>8}  {r.get('loss', ''):>8}  "
              f"{r.get('grad_norm', ''):>7}  {r.get('mean_q', ''):>8}  {r.get('eval_score', ''):>6}")


if __name__ == "__main__":
    main()
