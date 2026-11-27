# -*- coding: utf-8 -*-
"""阈值探针：把目录里每张图的指标打出来，看当前阈值卡在哪。

定阈值不能拍脑袋。跑一遍这个脚本，正常图和坏图的值分不分得开一眼就知道；
分不开说明这条规则对这批数据没用，或者该换指标。

    python tools/threshold_probe.py --src data/raw
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import quality


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw")
    a = ap.parse_args()

    exts = (".png", ".jpg", ".jpeg", ".webp")
    paths = sorted(os.path.join(a.src, n) for n in os.listdir(a.src) if n.lower().endswith(exts))
    rows = []
    print("%-42s %6s %8s %8s %8s %6s" % ("文件", "短边", "拉普拉斯", "过曝", "欠曝", "灰度σ"))
    for p in paths:
        info = quality.inspect(p)
        vals = {c.rule: c.value for c in info.checks}
        if "decode" not in vals or vals["decode"] < 1:
            print("%-42s 解码失败" % os.path.basename(p))
            continue
        rows.append(vals)
        flag = " " if info.ok else "X"
        print("%s%-42s %6.0f %8.1f %8.3f %8.3f %6.1f"
              % (flag, os.path.basename(p)[:42], vals["min_side"], vals["blur"],
                 vals["overexposed"], vals["underexposed"], vals["flat"]))

    if rows:
        print("\n分位（模糊值越低越糊）: min=%.1f  p25=%.1f  中位=%.1f  max=%.1f"
              % (min(r["blur"] for r in rows),
                 sorted(r["blur"] for r in rows)[len(rows) // 4],
                 sorted(r["blur"] for r in rows)[len(rows) // 2],
                 max(r["blur"] for r in rows)))
        print("当前阈值:", quality.RULES)


if __name__ == "__main__":
    main()
