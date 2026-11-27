# -*- coding: utf-8 -*-
"""去重：完全重复看内容哈希，近重复看感知哈希（pHash）。

生成的图经常出现「同一张图重跑一次、seed 换了但画面没变、放大再缩回来」这几类，
文件哈希抓不到，必须用能容忍像素级改动的指纹。这里用 pHash + 汉明距离聚类。
"""
from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image


def content_hash(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def _dct_matrix(n=32):
    """DCT-II 的正交基矩阵，用矩阵两次乘法代替 scipy.fft。"""
    k = np.arange(n)[:, None]
    x = np.arange(n)[None, :]
    return np.cos(np.pi * (2 * x + 1) * k / (2 * n))


_D = _dct_matrix(32)


def phash(im) -> int:
    """64 位感知哈希：32x32 灰度 → 二维 DCT → 左上 8x8 → 与中位数比较。"""
    gray = im.convert("L").resize((32, 32), Image.LANCZOS)
    arr = np.asarray(gray, dtype=np.float64)
    coef = _D @ arr @ _D.T
    low = coef[:8, :8]
    # DC 分量反映整体亮度，不参与比较，否则一张过曝图会被判成和原图不同
    med = np.median(low[1:, :])
    bits = (low > med).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(bool(b))
    return value


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def cluster(items, threshold=6):
    """按汉明距离做并查集聚类。

    items: [(key, phash)]，返回 [[key, ...], ...]，每组是一批近重复。
    复杂度 O(n^2)，n 上万时先按尺寸/均值分桶再比，这里没做——数据量级用不上。
    """
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if hamming(items[i][1], items[j][1]) <= threshold:
                union(i, j)

    groups = {}
    for i, (key, _) in enumerate(items):
        groups.setdefault(find(i), []).append(key)
    return [g for g in groups.values() if len(g) > 1]


def pick_keeper(paths, score):
    """一组近重复里留哪张。score: {path: (像素数, 字节数)}，先比像素再比体积。"""
    return max(paths, key=lambda p: score.get(p, (0, 0)))
