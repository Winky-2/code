"""
A2a_rename_by_table_letterbox640.py
============================================
依 A2 對照表，用【原始圖片檔名】的前綴（例如 100_jpg）去整個 data set 找對應檔，
改名成【新檔名】，再「等比例縮放 + 補黑邊」到 640x640（Roboflow 的 Fit (black edges)），
YOLO label（det / seg 自動判斷）同步換算。只複製，不動原始檔。

前綴比對規則：
    100_jpg.rf.<hash>.jpg  → 前綴 = 100_jpg（取 ".rf." 之前）
    100.jpg（沒有 rf 尾巴）→ 前綴 = 100_jpg
    是「完全相等」比對，所以 10_jpg 不會誤配到 100_jpg
    1. 先找完整檔名一模一樣的 → 唯一，直接用
    2. 找不到才用前綴；前綴在 data set 裡只有 1 個檔 → 用
    3. ⚠️ 前綴重複（例：112_jpg 在對照表有 2 列、data set 也有 2 個檔）→ 光靠前綴無法判斷
       哪個對哪個，由 DUP_MODE 決定
       skip 時：所有候選檔一樣 resize，放到 OUTPUT_DIR/重複前綴_手動挑/<前綴>/images, labels
                （保留原檔名），每個前綴資料夾附「待分配.txt」列出要分給哪些新檔名
       手動挑完 → 把圖改名成新檔名丟進 OUTPUT_DIR/images，label 同名丟進 labels

Fit (black edges)：
    s = 640 / max(W, H)，縮成 (round(W*s), round(H*s))，置中，其餘補 0（黑）
    label：X_640 = X * s + pad_left，Y_640 = Y * s + pad_top（再除 640 正規化）

輸出：OUTPUT_DIR/images, labels, qc, A2a_對照表.csv（含 scale/pad，可還原座標）

安裝需求：
    pip install opencv-python pandas numpy
"""
from pathlib import Path
import shutil

import cv2
import numpy as np
import pandas as pd

# ==================== 可手動修改 ====================
RUN_NOW = True

MAPPING_CSV = "data set/A2_merge_rename_對照表_A1.csv"
DATASET_DIR = "data set/Data_train/images"            # 👈 整個 data set 根目錄（會往下遞迴找）
OUTPUT_DIR = "rename_train_letterbox640"   # 👈 不可已存在

OUT_SIZE = 640
PAD_VALUE = 0                       # 黑邊
DUP_MODE = "skip"                   # 前綴重複時："skip" = 不猜、標 ❌（建議）
                                    #             "order" = 依 hash 排序後依序配（⚠️ 不保證正確）
QC_N = 0                           # 畫前 N 張 label 疊圖檢查（0 = 不畫）
DUP_SUBDIR = "重複前綴_手動挑"        # skip 時，重複前綴的候選檔放這裡

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def prefix_of(name):
    """100_jpg.rf.xxx.jpg -> 100_jpg；100.jpg -> 100_jpg"""
    p = Path(name)
    if ".rf." in p.name:
        return p.name.split(".rf.")[0]
    return f"{p.stem}_{p.suffix.lower().lstrip('.')}"


def imread_u(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def imwrite_u(p, img):
    ok, buf = cv2.imencode(Path(p).suffix, img)
    if ok:
        buf.tofile(str(p))
    return ok


def find_label(img_path, root=None):
    """同資料夾同名 .txt，或 images/ → labels/ 對應位置。
    用完整路徑換，所以 DATASET_DIR 直接指到 .../images 也找得到旁邊的 labels/。"""
    c1 = img_path.with_suffix(".txt")
    if c1.exists():
        return c1
    parts = list(img_path.resolve().parts)
    for i in range(len(parts) - 2, -1, -1):          # 從最靠近檔案的那層 images 開始換
        if parts[i] == "images":
            c2 = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
            if c2.exists():
                return c2
    return None


def process_one(src, out_img_path, out_lbl_path, root):
    """讀圖 → letterbox → 存圖；label 換算後存。回傳 (rec 欄位, canvas, new_lines) 或 None（讀圖失敗）。"""
    img = imread_u(src)
    if img is None:
        return None
    canvas, g = letterbox(img, OUT_SIZE, PAD_VALUE)
    imwrite_u(out_img_path, canvas)
    info = dict(g)
    lbl = find_label(src, root)
    new_lines = []
    if lbl is None:
        info["label"] = "無"
    else:
        new_lines, fmts = convert_label(lbl.read_text(encoding="utf-8").splitlines(), g, OUT_SIZE)
        out_lbl_path.write_text("\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")
        info.update({"label": "/".join(sorted(fmts)) or "空檔", "label行數": len(new_lines),
                     "原始label": str(lbl)})
    return info, canvas, new_lines


def letterbox(img, size, pad_value):
    H, W = img.shape[:2]
    s = size / max(W, H)
    nw, nh = max(1, round(W * s)), max(1, round(H * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    canvas = np.full((size, size) + img.shape[2:], pad_value, dtype=img.dtype)
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas[top:top + nh, left:left + nw] = resized
    # 用實際取整後尺寸算 scale，避免次像素誤差
    return canvas, {"W": W, "H": H, "scale_x": nw / W, "scale_y": nh / H,
                    "new_w": nw, "new_h": nh, "pad_left": left, "pad_top": top}


def convert_label(lines, g, size):
    """det（cls cx cy w h）或 seg（cls x1 y1 x2 y2 ...）自動判斷。回傳 (新行, 格式集合)。"""
    out, fmts = [], set()
    tx = lambda x: (x * g["W"] * g["scale_x"] + g["pad_left"]) / size
    ty = lambda y: (y * g["H"] * g["scale_y"] + g["pad_top"]) / size
    for line in lines:
        v = line.split()
        if not v:
            continue
        cls, n = v[0], [float(t) for t in v[1:]]
        if len(n) == 4:
            fmts.add("det")
            cx, cy, w, h = n
            new = [tx(cx), ty(cy), w * g["W"] * g["scale_x"] / size, h * g["H"] * g["scale_y"] / size]
        elif len(n) >= 6 and len(n) % 2 == 0:
            fmts.add("seg")
            new = [tx(t) if i % 2 == 0 else ty(t) for i, t in enumerate(n)]
        else:
            fmts.add(f"未知({len(n)}欄)")
            continue
        out.append(" ".join([cls] + [f"{t:.6f}" for t in new]))
    return out, fmts


def draw_qc(img, lines, size):
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img[..., :3].copy()
    for line in lines:
        n = [float(t) for t in line.split()[1:]]
        if len(n) == 4:
            cx, cy, w, h = [t * size for t in n]
            cv2.rectangle(vis, (int(cx - w / 2), int(cy - h / 2)),
                          (int(cx + w / 2), int(cy + h / 2)), (0, 255, 0), 1)
        else:
            pts = (np.array(n).reshape(-1, 2) * size).round().astype(np.int32)
            cv2.polylines(vis, [pts], True, (0, 255, 0), 1)
    return vis


def run():
    assert DUP_MODE in ("skip", "order"), "DUP_MODE 只能是 skip / order"
    root, out = Path(DATASET_DIR), Path(OUTPUT_DIR)
    if not root.exists():
        raise FileNotFoundError(f"❌ 找不到 {root.resolve()}")
    if out.exists():
        print(f"⚠️ {out} 已存在，請先刪除再跑（避免新舊混雜）。")
        return
    out_img, out_lbl, out_qc = out / "images", out / "labels", out / "qc"
    for d in (out_img, out_lbl) + ((out_qc,) if QC_N else ()):
        d.mkdir(parents=True)

    df = pd.read_csv(MAPPING_CSV, encoding="utf-8-sig")
    df["前綴"] = df["原始圖片檔名"].map(prefix_of)

    # 建 data set 索引
    all_imgs = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS
                      and out.resolve() not in p.resolve().parents)
    by_name, by_prefix = {}, {}
    for p in all_imgs:
        by_name.setdefault(p.name, []).append(p)
        by_prefix.setdefault(prefix_of(p.name), []).append(p)
    csv_prefix_cnt = df["前綴"].value_counts()
    print(f"=== A2a：對照表 {len(df)} 列，data set 影像 {len(all_imgs)} 張 ===")

    rows, n_qc = [], 0
    dup_done, n_dup_files = set(), 0
    for _, r in df.iterrows():
        rec = {"新檔名": r["新檔名"], "原始圖片檔名": r["原始圖片檔名"], "前綴": r["前綴"]}
        cand = by_name.get(r["原始圖片檔名"], [])
        how = "完整檔名"
        if len(cand) != 1:
            cand = by_prefix.get(r["前綴"], [])
            how = "前綴"
        if not cand:
            rec["狀態"] = "❌ data set 找不到此前綴"
            rows.append(rec)
            continue
        if len(cand) > 1 or (how == "前綴" and csv_prefix_cnt[r["前綴"]] > 1):
            same = df[df["前綴"] == r["前綴"]].sort_values("原始圖片檔名")
            rec["重複"] = f"對照表 {csv_prefix_cnt[r['前綴']]} 列 / data set {len(cand)} 檔：" \
                          + " | ".join(str(c.relative_to(root)) for c in cand[:4])
            if DUP_MODE == "skip" or len(same) != len(cand):
                pdir = out / DUP_SUBDIR / r["前綴"]
                rec["狀態"] = f"❌ 前綴重複，候選檔已放 {DUP_SUBDIR}/{r['前綴']}，請手動挑"
                rows.append(rec)
                if r["前綴"] in dup_done:          # 同一前綴的候選檔只處理一次
                    continue
                dup_done.add(r["前綴"])
                (pdir / "images").mkdir(parents=True)
                (pdir / "labels").mkdir()
                for c in cand:
                    res1 = process_one(c, pdir / "images" / c.name,
                                       pdir / "labels" / (c.stem + ".txt"), root)
                    n_dup_files += res1 is not None
                (pdir / "待分配.txt").write_text(
                    "要分配的新檔名（對照表裡的原始檔名）：\n"
                    + "\n".join(f"  {a}  ←  {b}" for a, b in zip(same["新檔名"], same["原始圖片檔名"]))
                    + f"\n\ndata set 候選檔（{len(cand)} 個，已 resize 放在 images/）：\n"
                    + "\n".join(f"  {c.name}" for c in cand)
                    + "\n\n挑好後：圖改名成新檔名放進 ../../images，label 同名放進 ../../labels\n",
                    encoding="utf-8")
                continue
            k = list(same["新檔名"]).index(r["新檔名"])
            cand, how = [sorted(cand, key=lambda c: c.name)[k]], "前綴⚠️依序配"
        src = cand[0]
        rec.update({"來源檔": str(src.relative_to(root)), "配對方式": how})

        res1 = process_one(src, out_img / f"{r['新檔名']}{src.suffix.lower()}",
                           out_lbl / f"{r['新檔名']}.txt", root)
        if res1 is None:
            rec["狀態"] = "❌ 讀圖失敗"
            rows.append(rec)
            continue
        info, canvas, new_lines = res1
        rec.update(info)
        lbl = None if info["label"] == "無" else True
        if n_qc < QC_N and new_lines:
            imwrite_u(out_qc / f"{r['新檔名']}_qc.png", draw_qc(canvas, new_lines, OUT_SIZE))
            n_qc += 1

        rec["狀態"] = "⚠️ 依序配" if "⚠️" in how else ("⚠️ 無 label" if lbl is None else "✅")
        rows.append(rec)

    res = pd.DataFrame(rows)
    res.to_csv(out / "A2a_對照表.csv", index=False, encoding="utf-8-sig")
    st = res["狀態"].astype(str)
    used = res["來源檔"].dropna().value_counts() if "來源檔" in res else pd.Series(dtype=int)
    print("\n=======================================================")
    print(f"✨ A2a 完成：{len(res)} 列")
    print(f"   ✅ 正常: {(st == '✅').sum()}")
    print(f"   ⚠️ 警告: {st.str.startswith('⚠️').sum()}")
    print(f"   ❌ 失敗: {st.str.startswith('❌').sum()}  👈 看 A2a_對照表.csv 的「狀態」「重複」欄")
    if (used > 1).any():
        print(f"   ⚠️ 有 {(used > 1).sum()} 個來源檔被重複使用，請檢查")
    if dup_done:
        print(f"   🗂️ 重複前綴 {len(dup_done)} 組（候選檔 {n_dup_files} 張已 resize）"
              f" → {out / DUP_SUBDIR}，每組看「待分配.txt」")
    print(f"📍 輸出: {out}/images, labels")
    print(f"📍 QC 疊圖: {out_qc}（先確認框/多邊形有對齊）")
    print("=======================================================")


if __name__ == "__main__":
    if RUN_NOW:
        run()
    else:
        print(__doc__)
        print("👉 確認設定後把 RUN_NOW 改成 True 再執行")
