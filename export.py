# -*- coding: utf-8 -*-
"""导出：把清洗后的图 + manifest 变成本地训练/评测都能直接吃的格式。

一份数据三种出口，各有各的用处：
  train.jsonl   训练侧用（一条一个样本，路径相对根目录，换机器不用改）；
  metadata.csv  给业务和标注同学看，可以用 Excel 打开；
  dataset.xlsx  带汇总页，交付时打包一起发。
"""
from __future__ import annotations

import json
import os

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

COLUMNS = ["id", "image", "caption", "width", "height", "aspect",
           "model", "seed", "source", "license", "sha1", "phash"]


def to_jsonl(rows, path, root):
    """训练格式：图片路径写成相对 root 的形式，标注字段用 caption 统一命名。"""
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            item = {
                "id": r["id"],
                "image": os.path.relpath(r["image"], root).replace("\\", "/"),
                "caption": r["caption"],
                "width": r["width"],
                "height": r["height"],
                "meta": {"model": r["model"], "seed": r["seed"], "sha1": r["sha1"],
                         "source": r.get("source", ""), "license": r.get("license", "")},
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return path


def to_frame(rows):
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame([{k: r.get(k) for k in COLUMNS} for r in rows])
    df["aspect"] = df["aspect"].astype(float).round(3)
    return df[COLUMNS]


def to_csv(rows, path):
    df = to_frame(rows)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def to_xlsx(rows, path, summary):
    """明细 + 汇总两个 sheet。列宽按内容估，表头加粗填色，长文本自动换行。"""
    df = to_frame(rows)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="明细", index=False)
        pd.DataFrame(list(summary.items()), columns=["指标", "值"]).to_excel(
            writer, sheet_name="汇总", index=False)

        head_fill = PatternFill("solid", fgColor="DCE9EA")
        for ws in writer.book.worksheets:
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.fill = head_fill
                cell.alignment = Alignment(horizontal="center")
            for i, col in enumerate(ws.columns, 1):
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[get_column_letter(i)].width = min(48, max(10, width * 1.9))
            ws.freeze_panes = "A2"
    return path


def to_rejects(rows, path):
    """被拒的图单独一张表：路径 + 命中规则 + 实际值，方便回头调阈值。"""
    df = pd.DataFrame([{"image": r["image"], "rule": r["rule"],
                        "value": r["value"], "threshold": r["threshold"]} for r in rows])
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path
