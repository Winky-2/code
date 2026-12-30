#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
compare_run.py — PC 與 Jetson 對照：同一張整張 X 光，兩邊算出的數值是否一致
===============================================================
步驟 1（兩台各跑一次，參數相同；每個項目寫成「影像路徑:年齡:性別」，性別 M 或 F）
    PC    ：python  compare_run.py examples\\001.jpg:17:M examples\\015.jpg:18:F -o pc.json
    Jetson：python3 compare_run.py examples/001.jpg:17:M examples/015.jpg:18:F -o jetson.json
    （GPR 模型沒用性別時可以只寫 影像路徑:年齡）
步驟 2（任一台）
    python compare_run.py --diff pc.json jetson.json

每張圖會對「所有偵測到的牙」都算一次(不用點選)，記錄未四捨五入的
像素長度 / 特徵值 / GPR mm。輸出的 JSON 只有數值與檔名，沒有影像。
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path


def collect(items, out):
    import cv2
    import numpy
    import pipeline as P

    info = {"device": P.device_name(), "backend": getattr(P, "BACKEND", "pt"),
            "python": platform.python_version(), "machine": platform.machine(),
            "numpy": numpy.__version__, "opencv": cv2.__version__}
    try:
        from importlib.metadata import version
        import torch, ultralytics
        info.update(torch=torch.__version__, ultralytics=ultralytics.__version__,
                    nnunetv2=version("nnunetv2"))
    except Exception as e:                                # 不影響對照，只是少記版本
        info["version_error"] = str(e)

    gpr = P.get_gpr()
    rows = []
    for item in items:
        parts = item.rsplit(":", 2)
        sex = parts.pop().upper() if parts[-1].upper() in P.SEX_CODE else None
        path, _, age = ":".join(parts).rpartition(":")
        if not path:
            sys.exit(f"參數要寫成 影像路徑:年齡:性別，目前是 {item!r}")
        if gpr.use_sex and sex is None:
            sys.exit(f"GPR 模型有用性別，參數要寫成 影像路徑:年齡:性別(M 或 F)，目前是 {item!r}")
        age = float(age)
        full = P.imread_u(path)
        if full is None:
            sys.exit(f"讀不到影像：{path}")
        Hf, Wf = full.shape[:2]
        boxes = P.detect_teeth(full)
        print(f"{Path(path).name}：{Wf}x{Hf}，偵測到 {len(boxes)} 顆")
        for i, b in enumerate(boxes):
            row = {"image": Path(path).name, "tooth": i + 1, "age": age, "sex": sex,
                   "box": b["box"], "det_conf": b["conf"]}
            crop, _ = P.crop_tooth(full, b["box"])
            m = P.measure(crop, None, normalized=gpr.normalized, full_wh=(Wf, Hf))
            row["ok"] = bool(m["ok"])
            if m["ok"]:
                mu, sd = gpr.predict(m["feat"], age, sex)
                row.update(len_px=float(m["len_orig"]), feat=float(m["feat"]),
                           raw_mm=mu, pred_mm=mu - P.OFFSET_MM, sd_mm=sd,
                           seg_conf=m["confs"][m["idx"]], n_masks=len(m["polys"]))
                print(f"  牙 #{i + 1}: len_px={row['len_px']:.3f}  feat={row['feat']:.3f}  "
                      f"mm={row['pred_mm']:.4f}")
            else:
                print(f"  牙 #{i + 1}: {m['msg']}")
            rows.append(row)
    Path(out).write_text(json.dumps({"info": info, "rows": rows}, ensure_ascii=False, indent=1),
                         encoding="utf-8")
    print(f"\n裝置：{info['device']}　已寫入 {out}")


KEYS = [("len_px", "像素長度"), ("feat", "特徵值"), ("pred_mm", "mm")]


def diff(fa, fb, tol_mm):
    A = json.loads(Path(fa).read_text(encoding="utf-8"))
    B = json.loads(Path(fb).read_text(encoding="utf-8"))
    for name, d in ((fa, A), (fb, B)):
        i = d["info"]
        print(f"{name}: {i.get('device')} | backend={i.get('backend')} | torch={i.get('torch')} | "
              f"ultralytics={i.get('ultralytics')} | nnunetv2={i.get('nnunetv2')} | opencv={i.get('opencv')}")
    ka = {(r["image"], r["tooth"]): r for r in A["rows"]}
    kb = {(r["image"], r["tooth"]): r for r in B["rows"]}
    bad = 0
    for k in sorted(set(ka) ^ set(kb)):
        print(f"❌ {k[0]} 牙 #{k[1]} 只出現在其中一邊(偵測顆數不同)")
        bad += 1
    print(f"\n{'影像':<14}{'牙':>3}  " + "  ".join(f"Δ{n:<8}" for _, n in KEYS) + "  框最大差")
    worst = 0.0
    for k in sorted(set(ka) & set(kb)):
        a, b = ka[k], kb[k]
        dbox = max(abs(x - y) for x, y in zip(a["box"], b["box"]))
        if not (a["ok"] and b["ok"]):
            flag = "" if a["ok"] == b["ok"] else "  ❌ 只有一邊分割成功"
            bad += bool(flag)
            print(f"{k[0]:<14}{k[1]:>3}  (兩邊皆無分割結果){flag}" if not flag else f"{k[0]:<14}{k[1]:>3}{flag}")
            continue
        ds = [abs(a[key] - b[key]) for key, _ in KEYS]
        worst = max(worst, ds[2])
        flag = "" if ds[2] <= tol_mm else "  ❌"
        bad += bool(flag)
        print(f"{k[0]:<14}{k[1]:>3}  " + "  ".join(f"{v:<9.4f}" for v in ds) + f"  {dbox:.5f}{flag}")
    print(f"\nmm 最大差 = {worst:.4f}（容許 {tol_mm} mm）")
    print("✅ 一致" if bad == 0 else f"❌ 有 {bad} 筆不一致")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="PC 與 Jetson 對照")
    ap.add_argument("items", nargs="*", help="影像路徑:年齡:性別(M/F)，可多個")
    ap.add_argument("-o", "--out", default="compare.json")
    ap.add_argument("--diff", nargs=2, metavar=("A.json", "B.json"))
    ap.add_argument("--tol-mm", type=float, default=0.05, help="mm 容許差(預設 0.05)")
    a = ap.parse_args()
    if a.diff:
        sys.exit(1 if diff(a.diff[0], a.diff[1], a.tol_mm) else 0)
    if not a.items:
        ap.error("請給 影像路徑:年齡:性別，或用 --diff")
    collect(a.items, a.out)
