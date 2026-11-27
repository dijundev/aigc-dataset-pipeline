# -*- coding: utf-8 -*-
"""图像质检规则：每条规则独立、可单测，返回结构化结果而不是抛异常。

设计原则：
  - 规则只看图本身，不依赖网络和模型，一条命令能跑完上万张；
  - 每条规则给出实际值和阈值，报告里能看出「为什么被判掉」；
  - 阈值集中放在 RULES 里，换业务只调这一处。
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageOps

# 阈值：短边 512 是多数生图模型的常见产出尺寸，低于它的图放大后细节是假的
RULES = {
    "min_side": 512,          # 短边下限（像素）
    "max_aspect": 3.0,        # 长宽比上限，超了当异常构图
    "blur_var": 55.0,         # Laplacian 方差下限，越低越糊
    "overexposed": 0.60,      # 亮度 >250 的像素占比上限
    "underexposed": 0.60,     # 亮度 <5 的像素占比上限
    "flat_std": 3.0,          # 灰度标准差下限，近乎纯色
    "max_side": 2048,         # 归一化时的长边上限
}


@dataclass
class Check:
    rule: str
    ok: bool
    value: float
    threshold: float
    note: str = ""

    def as_dict(self):
        return {"rule": self.rule, "ok": self.ok, "value": round(float(self.value), 4),
                "threshold": self.threshold, "note": self.note}


@dataclass
class ImageInfo:
    path: str
    width: int = 0
    height: int = 0
    mode: str = ""
    bytes: int = 0
    checks: list = field(default_factory=list)

    @property
    def ok(self):
        return all(c.ok for c in self.checks)

    @property
    def rejects(self):
        return [c for c in self.checks if not c.ok]

    def as_dict(self):
        return {"path": self.path, "width": self.width, "height": self.height,
                "mode": self.mode, "bytes": self.bytes, "ok": self.ok,
                "rejects": [c.rule for c in self.rejects],
                "checks": [c.as_dict() for c in self.checks]}


def load_rgb(path):
    """读图并统一成 RGB：EXIF 转正、透明底压白、不做任何缩放。"""
    with open(path, "rb") as f:
        raw = f.read()
    im = Image.open(io.BytesIO(raw))
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")
    return im, len(raw)


def normalize(im, max_side=None):
    """长边压到 max_side 以内，等比缩放，Lanczos 重采样。"""
    max_side = max_side or RULES["max_side"]
    w, h = im.size
    if max(w, h) <= max_side:
        return im
    scale = max_side / max(w, h)
    return im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)


def laplacian_var(im):
    """Laplacian 方差：先把短边缩到 512 再算，避免大图天然方差高。

    用切片移位实现 3x3 卷积核 [[0,1,0],[1,-4,1],[0,1,0]]，不依赖 OpenCV。
    """
    gray = np.asarray(im.convert("L"), dtype=np.float32)
    h, w = gray.shape
    short = min(h, w)
    if short > 512:
        scale = 512 / short
        gray = np.asarray(im.convert("L").resize((round(w * scale), round(h * scale)),
                                                 Image.LANCZOS), dtype=np.float32)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (-4 * gray[1:-1, 1:-1]
           + gray[:-2, 1:-1] + gray[2:, 1:-1]
           + gray[1:-1, :-2] + gray[1:-1, 2:])
    return float(lap.var())


def exposure_ratio(im):
    """返回 (过曝比例, 欠曝比例)。"""
    gray = np.asarray(im.convert("L"), dtype=np.uint8)
    total = gray.size
    return float((gray > 250).sum() / total), float((gray < 5).sum() / total)


def flat_std(im):
    """灰度标准差，用来抓纯色 / 近乎纯色的废图。"""
    gray = np.asarray(im.convert("L"), dtype=np.float32)
    return float(gray.std())


def inspect(path):
    """对单张图跑全部规则。解码失败也算一条规则，不让异常冒到批处理层。"""
    info = ImageInfo(path=path)
    try:
        im, nbytes = load_rgb(path)
    except Exception as e:  # 损坏文件、扩展名与内容不符
        info.checks.append(Check("decode", False, 0, 1, "无法解码: %s" % e))
        return info

    info.width, info.height = im.size
    info.mode = im.mode
    info.bytes = nbytes
    short, long_ = min(im.size), max(im.size)

    info.checks.append(Check("decode", True, 1, 1))
    info.checks.append(Check("min_side", short >= RULES["min_side"], short,
                             RULES["min_side"], "%dx%d" % im.size))
    ratio = long_ / max(1, short)
    info.checks.append(Check("aspect", ratio <= RULES["max_aspect"], ratio,
                             RULES["max_aspect"]))

    bv = laplacian_var(im)
    info.checks.append(Check("blur", bv >= RULES["blur_var"], bv, RULES["blur_var"]))

    over, under = exposure_ratio(im)
    info.checks.append(Check("overexposed", over <= RULES["overexposed"], over,
                             RULES["overexposed"]))
    info.checks.append(Check("underexposed", under <= RULES["underexposed"], under,
                             RULES["underexposed"]))

    fs = flat_std(im)
    info.checks.append(Check("flat", fs >= RULES["flat_std"], fs, RULES["flat_std"]))
    return info
