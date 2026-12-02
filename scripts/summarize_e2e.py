"""Summarize browser_task.html CSV exports for the end-to-end experiment.

Usage:
    python scripts/summarize_e2e.py --csv-dir runs/eval/e2e

Each CSV is one trial. The script reports success rate, completion time,
misclicks, failed drops and repeated target clicks, and writes a small figure
plus Markdown/LaTeX tables.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read_trial(path: Path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    condition = rows[0].get("condition") or "unknown"
    trial = rows[0].get("trial") or path.stem
    complete = next((r for r in rows if r.get("type") == "complete"), None)
    success = complete is not None
    total_ms = None
    if complete and complete.get("total_ms"):
        total_ms = float(complete["total_ms"])
    else:
        totals = [float(r["total_ms"]) for r in rows
                  if r.get("total_ms") not in (None, "")]
        if totals:
            total_ms = totals[-1]
    misclicks = sum(1 for r in rows if r.get("type") == "misclick")
    failed_drops = sum(1 for r in rows if r.get("type") == "failed_drop")
    repeat_targets = sum(1 for r in rows if r.get("type") == "repeat_target")
    if complete:
        misclicks = int(complete.get("misclicks") or misclicks)
        failed_drops = int(complete.get("failed_drops") or failed_drops)
        repeat_targets = int(complete.get("repeat_targets") or repeat_targets)
    return {
        "file": path.name,
        "condition": condition,
        "trial": trial,
        "success": success,
        "total_ms": total_ms,
        "misclicks": misclicks,
        "failed_drops": failed_drops,
        "repeat_targets": repeat_targets,
        "events": len(rows),
    }


def summarize(trials):
    out = {}
    for cond in sorted({t["condition"] for t in trials}):
        group = [t for t in trials if t["condition"] == cond]
        times = [t["total_ms"] / 1000.0 for t in group
                 if t["success"] and t["total_ms"] is not None]
        out[cond] = {
            "n": len(group),
            "success": sum(1 for t in group if t["success"]),
            "success_rate": sum(1 for t in group if t["success"]) / max(len(group), 1),
            "time_s_mean": statistics.mean(times) if times else None,
            "time_s_median": statistics.median(times) if times else None,
            "time_s_std": statistics.pstdev(times) if len(times) > 1 else 0.0,
            "time_s_min": min(times) if times else None,
            "time_s_max": max(times) if times else None,
            "misclicks_per_trial": statistics.mean(
                [t["misclicks"] for t in group]) if group else None,
            "failed_drops_per_trial": statistics.mean(
                [t["failed_drops"] for t in group]) if group else None,
            "repeat_targets_per_trial": statistics.mean(
                [t["repeat_targets"] for t in group]) if group else None,
        }
    return out


def fmt(v, nd=1):
    return "—" if v is None else f"{v:.{nd}f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv-dir", type=Path, default=ROOT / "runs" / "eval" / "e2e")
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "eval" / "e2e")
    p.add_argument("--fig-dir", type=Path,
                   default=ROOT / "docs" / "report" / "figures")
    args = p.parse_args()

    files = sorted(args.csv_dir.glob("*.csv"))
    if not files:
        raise SystemExit(f"no CSV files under {args.csv_dir}; export them from "
                         "apps/browser_task.html first")
    trials = [t for t in (read_trial(f) for f in files) if t]
    summary = summarize(trials)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    (args.out_dir / "summary.json").write_text(
        json.dumps({"trials": trials, "summary": summary}, indent=2,
                   ensure_ascii=False), encoding="utf-8")

    order = ["hand", "mouse"]
    conds = [c for c in order if c in summary] + [
        c for c in summary if c not in order]
    lines = [
        "| 条件 | n | 成功 | 成功率 | 完成时间 mean±std (s) | median (s) | 误点击/次 | 失败拖拽/次 | 重复点击/次 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in conds:
        s = summary[c]
        lines.append(
            f"| {c} | {s['n']} | {s['success']} | {s['success_rate']:.1%} | "
            f"{fmt(s['time_s_mean'])}±{fmt(s['time_s_std'])} | "
            f"{fmt(s['time_s_median'])} | "
            f"{fmt(s['misclicks_per_trial'], 2)} | "
            f"{fmt(s['failed_drops_per_trial'], 2)} | "
            f"{fmt(s['repeat_targets_per_trial'], 2)} |")
    md = "\n".join(lines) + "\n"
    (args.out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(md)

    tex = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"条件 & n & 成功率 & 完成时间 (s) & median (s) & 误点击/次 & 失败拖拽/次 \\",
        r"\midrule",
    ]
    for c in conds:
        s = summary[c]
        name = "手控" if c == "hand" else ("鼠标" if c == "mouse" else c)
        tex.append(
            f"{name} & {s['n']} & {s['success_rate']:.1%} & "
            f"{fmt(s['time_s_mean'])} $\\pm$ {fmt(s['time_s_std'])} & "
            f"{fmt(s['time_s_median'])} & "
            f"{fmt(s['misclicks_per_trial'], 2)} & "
            f"{fmt(s['failed_drops_per_trial'], 2)} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (args.out_dir / "summary.tex").write_text("\n".join(tex) + "\n",
                                               encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scripts.analysis.figure_style import PALETTE, apply, save

        apply()
        fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.7))
        x = list(range(len(conds)))
        means = [summary[c]["time_s_mean"] or 0 for c in conds]
        colors = [PALETTE["blue"] if c == "hand" else PALETTE["gray"]
                  for c in conds]
        axs[0].bar(x, means, color=colors, width=0.55)
        for i, c in enumerate(conds):
            vals = [t["total_ms"] / 1000.0 for t in trials
                    if t["condition"] == c and t["success"]
                    and t["total_ms"] is not None]
            if vals:
                axs[0].scatter([i] * len(vals), vals, color=PALETTE["red"],
                               s=12, alpha=0.7, zorder=3)
        axs[0].set_xticks(x)
        axs[0].set_xticklabels(["Hand" if c == "hand" else
                                ("Mouse" if c == "mouse" else c) for c in conds])
        axs[0].set_ylabel("completion time (s)")
        axs[0].set_title("Task completion time")
        axs[0].grid(axis="y", color="#DDDDDD")
        axs[0].grid(axis="x", visible=False)

        err = [summary[c]["misclicks_per_trial"] or 0 for c in conds]
        drop = [summary[c]["failed_drops_per_trial"] or 0 for c in conds]
        axs[1].bar(x, err, color=PALETTE["orange"], width=0.55, label="misclicks")
        axs[1].bar(x, drop, bottom=err, color=PALETTE["red"], width=0.55,
                   label="failed drops")
        axs[1].set_xticks(x)
        axs[1].set_xticklabels(["Hand" if c == "hand" else
                                ("Mouse" if c == "mouse" else c) for c in conds])
        axs[1].set_ylabel("per trial")
        axs[1].set_title("Errors")
        axs[1].legend(frameon=False)
        axs[1].grid(axis="y", color="#DDDDDD")
        axs[1].grid(axis="x", visible=False)
        fig.tight_layout()
        save(fig, args.fig_dir / "e2e_results")
    except Exception as exc:
        print(f"[warn] figure failed: {exc}")

    print(f"saved {args.out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
