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


def last_sps(out: str) -> float:
    """从日志里抓最后一条 'NN 步/秒'。日志是 UTF-16LE + BOM (可能还带一行拷贝), 读不了就返回 nan。"""
    logs = glob.glob(out + ".log")
    if not logs:
        return float("nan")
    try:
        with open(logs[0], encoding="utf-16", errors="replace") as f:
            txt = f.read()
    except Exception:
        return float("nan")
    m = re.findall(r"([\d.]+)\s*步/秒", txt)
    return float(m[-1]) if m else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description="看 run 进度")
    ap.add_argument("out", help="run 目录, 例如 runs/big_A")
    ap.add_argument("--tail", type=int, default=8, help="打印最近几行")
    args = ap.parse_args()

    rows = load_rows(args.out)
    if not rows:
        print(f"{args.out}: 还没有 log.csv (训练可能刚启动, 或还没到第一个 log-every)")
        return
    last_step = int(rows[-1]["step"])
    total = load_total(args.out)
    sps = last_sps(args.out)

    print(f"== {args.out} ==")
    if total:
        pct = 100.0 * last_step / total
        eta = (total - last_step) / sps / 3600 if sps == sps and sps > 0 else float("nan")
        print(f"步数   {last_step:,} / {total:,}  ({pct:.1f}%)   "
              f"速度 {sps:.0f} 步/秒   剩余约 {eta:.1f} 小时")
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
        worst = min(v for _s, v in tail)
        if worst < bv * 0.8:
            print(f"⚠ 最近评估比最佳低 {(1 - worst / bv) * 100:.0f}%, 值得考虑降 lr 或回滚到 best.npz")
        if len(evals) >= 3 and evals[-1][1] < evals[-2][1] < evals[-3][1]:
            print("⚠ 连续三个评估点下降")

    q = [fnum(r.get("mean_q")) for r in rows if r.get("mean_q")]
    q = [x for x in q if x == x]
    if len(q) >= 2:
        print(f"Q均值  {q[0]:.1f} -> {q[-1]:.1f}  ({q[-1] / max(q[0], 1e-9):.1f}×)")
        if q[-1] > 3 * q[0] and evals and evals[-1][1] < max(v for _s, v in evals) * 1.02:
            print("⚠ Q 涨了 3 倍以上但评估没涨 = 价值膨胀, 不是真的变强")

    print(f"\n最近 {args.tail} 行:")
    print(f"{'步数':>10}  {'训练均分':>8}  {'损失':>8}  {'梯度':>7}  {'Q均值':>8}  {'评估':>6}")
    for r in rows[-args.tail:]:
        print(f"{int(r['step']):>10,}  {r.get('train_score', ''):>8}  {r.get('loss', ''):>8}  "
              f"{r.get('grad_norm', ''):>7}  {r.get('mean_q', ''):>8}  {r.get('eval_score', ''):>6}")


if __name__ == "__main__":
    main()
