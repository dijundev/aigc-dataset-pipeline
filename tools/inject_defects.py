# -*- coding: utf-8 -*-
"""往 raw/ 里注入一批「真实会遇到」的坏样本，用来验证过滤器真的能拦住。

不做这一步，质检规则只是看起来合理：只有拿确实模糊、确实纯色、确实重复的图跑过，
才知道阈值定高还是定低。每条注入样本都会写进 manifest，
这样它和正常图在报告里是同一套口径。
"""
from __future__ import annotations

import argparse
import os
import sys

from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import providers


def pick_sources(raw_dir, n=2):
    names = sorted(n for n in os.listdir(raw_dir)
                   if n.lower().endswith((".png", ".jpg", ".jpeg")))
    return [os.path.join(raw_dir, n) for n in names[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--per-kind", type=int, default=2)
    a = ap.parse_args()

    srcs = pick_sources(a.raw, max(a.per_kind, 2))
    if not srcs:
        raise SystemExit("raw 目录里没有图，先跑 pipeline.py gen")

    def save(im, name, base, kind, prompt):
        dst = os.path.join(a.raw, name)
        im.save(dst)
        providers.append(a.raw, {"id": os.path.splitext(name)[0], "prompt": prompt,
                                 "seed": 0, "model": base.get("model", "mock-v1"),
                                 "size": "%dx%d" % im.size, "provider": "inject-" + kind,
                                 "source": "inject:" + kind, "license": "demo-only",
                                 "path": dst, "elapsed_s": 0.0})

    for i, src in enumerate(srcs[:a.per_kind]):
        name = os.path.splitext(os.path.basename(src))[0]
        im = Image.open(src).convert("RGB")
        # 提示词沿用源图那条：同一 prompt 重跑出来一堆糊图，是生图数据最常见的场景
        prompt = ""
        for row in providers.read_manifest(a.raw):
            if os.path.basename(row["path"]) == os.path.basename(src):
                prompt = row["prompt"]
                break
        base = {"model": "mock-v1"}

        save(im.filter(ImageFilter.GaussianBlur(radius=5)), name + "_blur.png", base, "blur", prompt)
        save(Image.new("RGB", im.size, (248, 248, 248)), name + "_flat.png", base, "flat", prompt)
        save(im.resize((300, 300), Image.LANCZOS), name + "_small.png", base, "small", prompt)

        # 近重复：缩放一圈再拉回来 + 亮度微调，文件哈希全变、画面几乎一样
        w, h = im.size
        near = im.resize((int(w * 0.85), int(h * 0.85)), Image.LANCZOS).resize((w, h), Image.LANCZOS)
        near = ImageEnhance.Brightness(near).enhance(1.02)
        save(near, name + "_near.png", base, "near_dup", prompt)

    # 完全重复：字节级一致，只是文件名不同
    for src in srcs[:1]:
        name = os.path.splitext(os.path.basename(src))[0] + "_copy.png"
        with open(src, "rb") as f, open(os.path.join(a.raw, name), "wb") as g:
            g.write(f.read())
        providers.append(a.raw, {"id": os.path.splitext(name)[0], "prompt": "duplicate",
                                 "seed": 0, "model": "mock-v1", "size": "",
                                 "provider": "inject-exact_dup",
                                 "source": "inject:exact_dup", "license": "demo-only",
                                 "path": os.path.join(a.raw, name), "elapsed_s": 0.0})

    print("已注入缺陷样本到 %s" % a.raw)


if __name__ == "__main__":
    main()
