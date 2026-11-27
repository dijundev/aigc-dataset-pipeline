# -*- coding: utf-8 -*-
"""只测容易错、又不依赖网络的部分：指纹稳定性、去重分组、质检判定、导出格式。

跑法：pytest -q
"""
import json
import os
import sys

import numpy as np
import pytest
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dedupe
import export
import providers
import quality


def make_image(path, size=(640, 640), seed=0, flat=False):
    """造一张有结构的图：渐变底 + 随机色块，保证拉普拉斯方差足够高。"""
    rng = np.random.default_rng(seed)
    if flat:
        arr = np.full((size[1], size[0], 3), 240, dtype=np.uint8)
    else:
        y = np.linspace(0, 255, size[1])[:, None]
        base = np.repeat(y, size[0], axis=1)
        arr = np.stack([base, base[::-1], base * 0.6], axis=-1).astype(np.uint8)
        for _ in range(12):
            x0, y0 = rng.integers(0, size[0] - 60), rng.integers(0, size[1] - 60)
            arr[y0:y0 + 60, x0:x0 + 60] = rng.integers(0, 255, 3)
    Image.fromarray(arr).save(path)
    return path


def test_phash_survives_reencode(tmp_path):
    """JPEG 有损压缩之后指纹应当基本不变，否则去重会漏。"""
    p1 = make_image(str(tmp_path / "a.png"))
    p2 = str(tmp_path / "b.jpg")
    Image.open(p1).convert("RGB").save(p2, "JPEG", quality=88)

    h1 = dedupe.phash(Image.open(p1))
    h2 = dedupe.phash(Image.open(p2))
    assert dedupe.hamming(h1, h2) <= 6


def test_phash_differs_for_different_images(tmp_path):
    p1 = make_image(str(tmp_path / "a.png"), seed=1)
    p2 = make_image(str(tmp_path / "b.png"), seed=2)
    assert dedupe.hamming(dedupe.phash(Image.open(p1)),
                          dedupe.phash(Image.open(p2))) > 10


def test_cluster_groups_near_duplicates():
    items = [("a", 0b0), ("b", 0b111), ("c", 0b11111 << 20)]
    groups = dedupe.cluster(items, threshold=4)
    assert any("a" in g and "b" in g for g in groups)
    assert not any("c" in g for g in groups)


def test_keeper_prefers_first_field():
    score = {"low.jpg": (1, 100, 100), "high.jpg": (1, 400000, 500), "fake.jpg": (0, 900000, 900)}
    assert dedupe.pick_keeper(["low.jpg", "high.jpg", "fake.jpg"], score) == "high.jpg"


def test_blur_lowers_laplacian(tmp_path):
    p1 = make_image(str(tmp_path / "sharp.png"))
    p2 = str(tmp_path / "blur.png")
    Image.open(p1).filter(ImageFilter.GaussianBlur(radius=5)).save(p2)
    assert quality.laplacian_var(Image.open(p1)) > 10 * quality.laplacian_var(Image.open(p2))


def test_flat_image_rejected(tmp_path):
    p = make_image(str(tmp_path / "flat.png"), flat=True)
    info = quality.inspect(p)
    assert not info.ok
    assert "flat" in [c.rule for c in info.rejects]


def test_small_image_rejected(tmp_path):
    p = make_image(str(tmp_path / "small.png"), size=(200, 200))
    info = quality.inspect(p)
    assert not info.ok
    assert "min_side" in [c.rule for c in info.rejects]


def test_corrupt_file_does_not_raise(tmp_path):
    p = tmp_path / "broken.png"
    p.write_bytes(b"not an image")
    info = quality.inspect(str(p))
    assert not info.ok
    assert info.checks[0].rule == "decode"


def test_transparent_png_flattened_to_white(tmp_path):
    p = str(tmp_path / "alpha.png")
    im = Image.new("RGBA", (600, 600), (0, 0, 0, 0))
    im.paste((200, 30, 30, 255), (100, 100, 400, 400))
    im.save(p)
    rgb, _ = quality.load_rgb(p)
    assert rgb.mode == "RGB"
    assert rgb.getpixel((5, 5))[0] > 240  # 透明处被压成白底


def test_normalize_never_upscales(tmp_path):
    p = make_image(str(tmp_path / "s.png"), size=(300, 300))
    im, _ = quality.load_rgb(p)
    assert quality.normalize(im, max_side=2048).size == (300, 300)


def test_jsonl_uses_relative_path(tmp_path):
    rows = [{"id": "x", "image": str(tmp_path / "clean" / "x.jpg"), "caption": "c",
             "width": 1024, "height": 1024, "aspect": 1.0, "model": "m", "seed": 1,
             "sha1": "h", "phash": "0"}]
    out = str(tmp_path / "train.jsonl")
    export.to_jsonl(rows, out, str(tmp_path))
    rec = json.loads(open(out, encoding="utf-8").readline())
    assert rec["image"] == "clean/x.jpg"
    assert rec["caption"] == "c"


def test_mock_provider_appends_manifest(tmp_path):
    pool = tmp_path / "pool"
    pool.mkdir()
    make_image(str(pool / "one.png"))
    out = tmp_path / "raw"
    p = providers.MockProvider(str(pool))
    p.generate("一只杯子", str(out), seed=0)
    p.generate("一支笔", str(out), seed=1)
    rows = providers.read_manifest(str(out))
    assert len(rows) == 2
    assert rows[0]["prompt"] == "一只杯子"
    assert os.path.exists(rows[0]["path"])
