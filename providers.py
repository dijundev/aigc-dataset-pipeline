# -*- coding: utf-8 -*-
"""生成端：把「提示词 → 图片文件 + 一条 manifest」封装成可替换的 provider。

两种实现：
  MockProvider          从本地图库按提示词取图，用来在不烧 token 的情况下把管线跑通；
  OpenAICompatProvider  走 /v1/images/generations，任何兼容 OpenAI 的服务都能接
                        （官方、DashScope、硅基流动、本地 SD WebUI 的兼容层等）。

manifest 每行一条：提示词、seed、模型、尺寸、耗时、文件路径。
这行记录是后面做「图文对齐」和「按模型/提示词分组统计」的唯一依据，不能省。
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request

FIELDS = ("id", "prompt", "negative", "seed", "model", "size", "provider",
          "source", "license", "path", "elapsed_s")


def record_dir(root):
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, "manifest.jsonl")


def append(root, row):
    with open(record_dir(root), "a", encoding="utf-8") as f:
        f.write(json.dumps({k: row.get(k) for k in FIELDS}, ensure_ascii=False) + "\n")


def read_manifest(root):
    path = record_dir(root)
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _image_id(prompt, seed, model):
    return hashlib.sha1(("%s|%s|%s" % (prompt, seed, model)).encode()).hexdigest()[:12]


class MockProvider:
    """从本地素材库取图，模拟「生成结果」。

    存在的意义是把生成之外的所有环节（质检、去重、导出、报告）变成可离线复现的，
    CI 里也能跑。真接生成接口时换 OpenAICompatProvider，下游代码一行不用改。
    """

    name = "mock"

    def __init__(self, pool_dir):
        # pool_dir 可以是多个目录，用 ; 或 , 分隔
        dirs = [d for d in pool_dir.replace(";", ",").split(",") if d.strip()]
        self.pool = []
        for d in dirs:
            d = d.strip()
            self.pool.extend(
                os.path.join(d, n) for n in sorted(os.listdir(d))
                if n.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
            )
        if not self.pool:
            raise RuntimeError("素材库为空: %s" % pool_dir)

    def generate(self, prompt, out_dir, seed=0, size="1024x1024", model="mock-v1", **kw):
        # 按 seed 顺序取，保证每次跑复现同一批图；要随机就换 seed
        src = self.pool[seed % len(self.pool)]
        iid = _image_id(prompt, seed, model)
        ext = os.path.splitext(src)[1].lower()
        dst = os.path.join(out_dir, iid + ext)
        os.makedirs(out_dir, exist_ok=True)
        with open(src, "rb") as f, open(dst, "wb") as g:
            g.write(f.read())
        row = {"id": iid, "prompt": prompt, "negative": kw.get("negative", ""),
               "seed": seed, "model": model, "size": size, "provider": self.name,
               "source": "pool:" + os.path.basename(src),
               "license": kw.get("license", "demo-only"),
               "path": dst, "elapsed_s": 0.0}
        append(out_dir, row)
        return row


class OpenAICompatProvider:
    """OpenAI 兼容的 images/generations。

    只依赖标准库 urllib，不引入 SDK：请求体是什么样，看 _post 那十几行就够了。
    """

    name = "openai-compat"

    def __init__(self, base_url, api_key, model="gpt-image-1", timeout=120, retries=3):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.retries = retries

    def _post(self, payload):
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            self.base_url + "/images/generations", data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + self.api_key},
            method="POST")
        last = None
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read().decode())
            except urllib.error.HTTPError as e:
                last = e
                # 4xx 是参数问题，重试没意义；429 和 5xx 才退避
                if e.code != 429 and e.code < 500:
                    raise
                time.sleep(1.5 * (attempt + 1))
            except urllib.error.URLError:
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError("生成失败，已重试 %d 次: %s" % (self.retries, last))

    def generate(self, prompt, out_dir, seed=0, size="1024x1024", model=None, **kw):
        model = model or self.model
        payload = {"model": model, "prompt": prompt, "n": 1, "size": size,
                   "response_format": "b64_json"}
        if kw.get("negative"):
            payload["negative_prompt"] = kw["negative"]
        if seed:
            payload["seed"] = seed
        t0 = time.time()
        resp = self._post(payload)
        item = resp["data"][0]
        if item.get("b64_json"):
            raw = base64.b64decode(item["b64_json"])
        else:
            with urllib.request.urlopen(item["url"], timeout=self.timeout) as r:
                raw = r.read()
        iid = _image_id(prompt, seed, model)
        os.makedirs(out_dir, exist_ok=True)
        dst = os.path.join(out_dir, iid + ".png")
        with open(dst, "wb") as f:
            f.write(raw)
        row = {"id": iid, "prompt": prompt, "negative": kw.get("negative", ""),
               "seed": seed, "model": model, "size": size, "provider": self.name,
               "source": "api:" + model,
               "license": kw.get("license", ""),
               "path": dst, "elapsed_s": round(time.time() - t0, 2)}
        append(out_dir, row)
        return row


def build(name, **kw):
    if name in ("mock", None):
        return MockProvider(kw["pool_dir"])
    if name in ("openai", "openai-compat"):
        return OpenAICompatProvider(kw["base_url"], kw["api_key"], kw.get("model", "gpt-image-1"))
    raise ValueError("未知 provider: %s" % name)
