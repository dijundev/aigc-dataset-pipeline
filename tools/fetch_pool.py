# -*- coding: utf-8 -*-
"""把素材图拉下来放进 data/pool/。

仓库里不放图片，一是体积，二是这些图只是拿来看管线跑不跑得通的占位素材。
默认用 picsum（Unsplash 授权图，随机照片），换自己的素材库就把 --url 指过去。

    python tools/fetch_pool.py --n 8
"""
from __future__ import annotations

import argparse
import os
import urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--url", default="https://picsum.photos/seed/obj{i}/1024/1024")
    ap.add_argument("--out", default="data/pool")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    for i in range(1, a.n + 1):
        dst = os.path.join(a.out, "p%02d.jpg" % i)
        if os.path.exists(dst):
            print("跳过（已存在）", dst)
            continue
        url = a.url.format(i=i)
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(dst, "wb") as f:
                f.write(r.read())
            print("ok", dst)
        except Exception as e:
            print("失败", url, e)


if __name__ == "__main__":
    main()
