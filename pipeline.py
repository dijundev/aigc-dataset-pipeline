# -*- coding: utf-8 -*-
"""文生图数据集管线：采集 → 质检 → 去重 → 归一化入库 → 转训练格式 → 出报告。

一条命令跑完全程：
    python pipeline.py run --src data/raw --out out

单独跑生成（换成真接口才有意义）：
    python pipeline.py gen --prompts prompts.txt --provider openai \\
        --base-url https://api.openai.com/v1 --api-key sk-xxx --out data/raw

为什么要有「漏斗」：数据工程的活不是把图收上来，而是每一步都能说清丢了多少、为什么丢。
report.json 里每一级都记了数量和原因，交付时按这个对账。
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import sys
import time

from PIL import Image

import dedupe
import export
import providers
import quality

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def scan(src):
    exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    out = []
    for root, _, files in os.walk(src):
        for n in sorted(files):
            if n.lower().endswith(exts):
                out.append(os.path.join(root, n))
    return out


def captions_from_manifest(src):
    """manifest 里的 prompt 是唯一可信的图文对应关系，按文件名（id）建表。"""
    table = {}
    for row in providers.read_manifest(src):
        table[os.path.basename(row["path"])] = row
        table[os.path.splitext(os.path.basename(row["path"]))[0]] = row
    return table


def run(src, out, min_side=None, threshold=6):
    if min_side:
        quality.RULES["min_side"] = min_side
    os.makedirs(os.path.join(out, "clean"), exist_ok=True)
    t0 = time.time()

    files = scan(src)
    signs = captions_from_manifest(src)
    print("扫描到 %d 张图" % len(files))

    # ---- 1. 质检
    passed, rejected = [], []
    rule_hits = collections.Counter()
    reject_paths = set()
    for path in files:
        info = quality.inspect(path)
        if info.ok:
            passed.append(info)
        else:
            reject_paths.add(path)
            for c in info.rejects:
                rule_hits[c.rule] += 1
                rejected.append({"image": path, "rule": c.rule,
                                 "value": c.value, "threshold": c.threshold})
    print("质检通过 %d / 拒绝 %d 张（命中 %d 条规则）"
          % (len(passed), len(reject_paths), len(rejected)))

    # ---- 2. 完全重复（内容哈希）先摘一遍，省掉后面的 pHash 计算
    # 谁留下：非注入样本优先，其次 manifest 里的原始样本（同一张图重跑出来的字节副本一律丢）
    def is_derived(path):
        rec = signs.get(os.path.basename(path)) or {}
        return str(rec.get("provider", "")).startswith("inject")

    seen_hash, uniq = {}, []
    exact_dupes = 0
    for info in sorted(passed, key=lambda i: (is_derived(i.path), i.path)):
        with open(info.path, "rb") as f:
            h = dedupe.content_hash(f.read())
        if h in seen_hash:
            exact_dupes += 1
            rejected.append({"image": info.path, "rule": "exact_dup",
                             "value": 0, "threshold": 0})
            continue
        seen_hash[h] = info.path
        info.__dict__["sha1"] = h
        uniq.append(info)

    # ---- 3. 近重复（pHash 聚类），每组只留一张：优先非注入、再比分辨率、最后比体积
    prints, meta = [], {}
    for info in uniq:
        im, _ = quality.load_rgb(info.path)
        prints.append((info.path, dedupe.phash(im)))
        meta[info.path] = (0 if is_derived(info.path) else 1, info.width * info.height, info.bytes)
    groups = dedupe.cluster(prints, threshold=threshold)
    drop = set()
    for g in groups:
        keep = dedupe.pick_keeper(g, meta)
        drop.update(p for p in g if p != keep)
    near_dupes = len(drop)
    for p in sorted(drop):
        rejected.append({"image": p, "rule": "near_dup", "value": threshold, "threshold": threshold})
    kept = [i for i in uniq if i.path not in drop]
    print("完全重复 %d，近重复 %d（%d 组），入库 %d" % (exact_dupes, near_dupes, len(groups), len(kept)))

    # ---- 4. 归一化入库 + 组装导出记录
    rows = []
    for info in kept:
        im, _ = quality.load_rgb(info.path)
        im = quality.normalize(im)
        name = os.path.splitext(os.path.basename(info.path))[0] + ".jpg"
        dst = os.path.join(out, "clean", name)
        im.save(dst, "JPEG", quality=95, optimize=True, subsampling=0)
        key = os.path.basename(info.path)
        rec = signs.get(key) or signs.get(os.path.splitext(key)[0]) or {}
        rows.append({
            "id": os.path.splitext(name)[0],
            "image": dst,
            "caption": rec.get("prompt") or os.path.splitext(key)[0],
            "width": im.width, "height": im.height,
            "aspect": im.width / max(1, im.height),
            "model": rec.get("model", "unknown"),
            "seed": rec.get("seed", 0),
            "source": rec.get("source", "") or "",
            "license": rec.get("license", "") or "",
            "sha1": info.__dict__.get("sha1", ""),
            "phash": "%016x" % dict(prints)[info.path] if info.path in dict(prints) else "",
        })

    # ---- 5. 导出三种格式
    export.to_jsonl(rows, os.path.join(out, "train.jsonl"), out)
    export.to_csv(rows, os.path.join(out, "metadata.csv"))
    export.to_rejects(rejected, os.path.join(out, "rejects.csv"))

    sizes = collections.Counter("%dx%d" % (r["width"], r["height"]) for r in rows)
    ratio = collections.Counter(round(r["aspect"], 2) for r in rows)
    summary = {
        "输入张数": len(files),
        "质检通过": len(passed),
        "质检拒绝": len(reject_paths),
        "完全重复": exact_dupes,
        "近重复": near_dupes,
        "最终入库": len(rows),
        "留存率": "%.1f%%" % (100.0 * len(rows) / max(1, len(files))),
        "耗时(秒)": round(time.time() - t0, 2),
    }
    export.to_xlsx(rows, os.path.join(out, "dataset.xlsx"), summary)

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "src": os.path.abspath(src),
        "funnel": summary,
        "rejects_by_rule": dict(rule_hits) | {"exact_dup": exact_dupes, "near_dup": near_dupes},
        "duplicate_clusters": len(groups),
        "size_dist": dict(sizes.most_common(10)),
        "aspect_dist": dict(ratio.most_common(10)),
        "thresholds": quality.RULES,
    }
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n漏斗：%d → %d → %d" % (len(files), len(passed), len(rows)))
    print("产物：train.jsonl / metadata.csv / dataset.xlsx / rejects.csv / report.json")
    return report


def gen(prompts_path, out, provider, **kw):
    with open(prompts_path, encoding="utf-8") as f:
        prompts = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    p = providers.build(provider, **kw)
    for i, prompt in enumerate(prompts):
        row = p.generate(prompt, out, seed=kw.get("seed", 0) + i,
                         size=kw.get("size", "1024x1024"))
        print("[%02d] %s -> %s" % (i + 1, prompt[:36], os.path.basename(row["path"])))
    print("共 %d 张，manifest: %s" % (len(prompts), os.path.join(out, "manifest.jsonl")))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="跑完整管线")
    r.add_argument("--src", default="data/raw")
    r.add_argument("--out", default="out")
    r.add_argument("--min-side", type=int, default=None)
    r.add_argument("--dup-threshold", type=int, default=6)

    g = sub.add_parser("gen", help="按提示词生成")
    g.add_argument("--prompts", required=True)
    g.add_argument("--out", default="data/raw")
    g.add_argument("--provider", default="mock", choices=["mock", "openai"])
    g.add_argument("--pool-dir", default=None, help="mock 模式的素材库")
    g.add_argument("--base-url", default="")
    g.add_argument("--api-key", default="")
    g.add_argument("--model", default="gpt-image-1")
    g.add_argument("--size", default="1024x1024")
    g.add_argument("--seed", type=int, default=0)

    a = ap.parse_args()
    if a.cmd == "run":
        run(a.src, a.out, a.min_side, a.dup_threshold)
    else:
        gen(a.prompts, a.out, a.provider, pool_dir=a.pool_dir, base_url=a.base_url,
            api_key=a.api_key, model=a.model, size=a.size, seed=a.seed)


if __name__ == "__main__":
    main()
