"""
A2b_letterbox640.py
============================================
單純 resize：把 INPUT_DIR 底下所有影像「等比例縮放 + 補黑邊」到 640x640
（Roboflow 的 Fit (black edges)），檔名不變。
有 labels/ 的話 YOLO label（det / seg 自動判斷）同步換算；沒有就只做圖。
只複製，不動原始檔。

    s = 640 / max(W, H)，縮成 (round(W*s), round(H*s))，置中，其餘補 0（黑）
    label：X_640 = X * s + pad_left，Y_640 = Y * s + pad_top（再除 640 正規化）

輸入結構（兩種都可）：
    INPUT_DIR/images/*.jpg + INPUT_DIR/labels/*.txt
    INPUT_DIR/*.jpg（+ 同資料夾同名 .txt）
輸出：OUTPUT_DIR/images, labels, A2b_resize紀錄.csv（含 scale/pad，可還原座標）

安裝需求：
    pip install opencv-python pandas numpy
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# ==================== 可手動修改 ====================
RUN_NOW = True

INPUT_DIR = "rename_train_letterbox640/重複前綴_手動挑"          # 👈 要 resize 的資料夾
OUTPUT_DIR = "Data_train_letterbox640"     # 👈 不可已存在

OUT_SIZE = 640
PAD_VALUE = 0                              # 黑邊

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def imread_u(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def imwrite_u(p, img):
    ok, buf = cv2.imencode(Path(p).suffix, img)
    if ok:
        buf.tofile(str(p))
    return ok


def letterbox(img, size, pad_value):
    H, W = img.shape[:2]
    s = size / max(W, H)
    nw, nh = max(1, round(W * s)), max(1, round(H * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    canvas = np.full((size, size) + img.shape[2:], pad_value, dtype=img.dtype)
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, {"W": W, "H": H, "scale_x": nw / W, "scale_y": nh / H,
                    "new_w": nw, "new_h": nh, "pad_left": left, "pad_top": top}


def convert_label(lines, g, size):
    """det（cls cx cy w h）或 seg（cls x1 y1 ...）自動判斷。"""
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


def find_label(img_path):
    c1 = img_path.with_suffix(".txt")
    if c1.exists():
        return c1
    parts = list(img_path.resolve().parts)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == "images":
            c2 = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
            if c2.exists():
                return c2
    return None


def run():
    src, out = Path(INPUT_DIR), Path(OUTPUT_DIR)
    if not src.exists():
        raise FileNotFoundError(f"❌ 找不到 {src.resolve()}")
    if out.exists():
        print(f"⚠️ {out} 已存在，請先刪除再跑。")
        return
    out_img, out_lbl = out / "images", out / "labels"
    out_img.mkdir(parents=True)
    out_lbl.mkdir()

    imgs = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    print(f"=== A2b：{len(imgs)} 張 → {OUT_SIZE}x{OUT_SIZE} letterbox ===")

    rows = []
    for p in imgs:
        rec = {"檔名": p.name, "來源": str(p)}
        img = imread_u(p)
        if img is None:
            rec["狀態"] = "❌ 讀圖失敗"
            rows.append(rec)
            continue
        if (out_img / p.name).exists():
            rec["狀態"] = "❌ 檔名重複（子資料夾有同名檔），略過"
            rows.append(rec)
            continue
        canvas, g = letterbox(img, OUT_SIZE, PAD_VALUE)
        imwrite_u(out_img / p.name, canvas)
        rec.update(g)

        lbl = find_label(p)
        if lbl is None:
            rec.update({"label": "無", "狀態": "✅（無 label）"})
        else:
            lines, fmts = convert_label(lbl.read_text(encoding="utf-8").splitlines(), g, OUT_SIZE)
            (out_lbl / (p.stem + ".txt")).write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            rec.update({"label": "/".join(sorted(fmts)) or "空檔", "label行數": len(lines),
                         "狀態": "⚠️ label 有無法辨識的行" if any("未知" in f for f in fmts) else "✅"})
        rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(out / "A2b_resize紀錄.csv", index=False, encoding="utf-8-sig")
    st = df["狀態"].astype(str)
    print("\n=======================================================")
    print(f"✨ A2b 完成：{len(df)} 張")
    print(f"   ✅ 正常: {st.str.startswith('✅').sum()}（其中無 label {(st == '✅（無 label）').sum()}）")
    print(f"   ⚠️ 警告: {st.str.startswith('⚠️').sum()}")
    print(f"   ❌ 失敗: {st.str.startswith('❌').sum()}  👈 看 A2b_resize紀錄.csv")
    print(f"📍 輸出: {out}/images, labels")
    print("=======================================================")


if __name__ == "__main__":
    if RUN_NOW:
        run()
    else:
        print(__doc__)
        print("👉 確認設定後把 RUN_NOW 改成 True 再執行")
