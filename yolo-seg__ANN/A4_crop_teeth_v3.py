"""
A4_crop_teeth_yolov11_v3.py
============================
前置：先跑 A2a，產生 WEIGHTS_PATH
流程：對每張X光跑全牙齒偵測 -> label裡「每一顆」牙的GT框各自和偵測框做IoU配對
      -> 每顆牙裁成一張單獨圖片 -> 輸出Excel(QC) -> 印出 test 指標(仿 B2)

label格式：YOLO detection，一行一顆牙 "class cx cy w h"（一張圖可多行）
輸出檔名：<原檔名>_t<第幾行>.<副檔名>，例如 IMG001_t0.jpg、IMG001_t1.jpg

資料夾結構(自動判斷)：
  - INPUT_DIR/images + INPUT_DIR/labels  (Roboflow 標準結構)
  - 或圖片與 .txt 直接放在 INPUT_DIR 底下
某張圖找不到 label 時：改用「純偵測模式」，偵測到的每一顆牙都裁
  (輸出檔名 <原檔名>_d<第幾顆>，依由左到右排序)，Excel 狀態標 🔍；不列入指標

*** v3 變更：test 指標(對應 B2 的 Mask 指標，這裡是 Box) ***
- 逐張 Box mAP50-95：conf ≥ AP_CONF 的所有偵測框 vs 該張所有 GT 框，
  IoU 0.50:0.05:0.95，依信心度貪婪配對 → 101 點內插 AP，10 個取平均(同 B2)。
- 逐顆 Box IoU / Dice：每個 GT 框 vs conf ≥ CONF_THRESHOLD 的偵測框中 IoU 最高的一個
  (= 裁切時配對用的那個)。沒有偵測 → 0。
- 整體(pooled) IoU / Dice：全部 GT 框的交集/預測/GT 像素面積加總後算一次。
- 偵測召回率：最佳 IoU ≥ 0.5 的 GT 框比例。
⚠️ 裁切本身完全沒變，只多了一次 AP_CONF 推論(算 mAP 用)與指標欄位。
⚠️ 逐張 mAP ≠ model.val() 的整體 mAP；若 test label 只標部分牙，
   其他牙的偵測會被算成 FP 拉低 mAP，IoU/Dice 不受影響。

安裝需求：
    pip install ultralytics pandas opencv-python openpyxl
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# ---------------- 設定區 ----------------
WEIGHTS_PATH = "train_crop_yolov11_run/weights_ready.pt"   # 👈 A2a 的輸出
INPUT_DIR = "data set/test_crop_yolov11/test"                         # 👈 要裁切的資料夾(images/ + labels/，detection格式)

CROPPED_OUTPUT_DIR = "A4_cropped_test_new_yolov11"                  # 👈 裁切後單顆牙圖片
CROP_MANIFEST_XLSX = "A4_裁切結果_test_new_yolov11.xlsx"                  # 👈 明細與QC + 指標

IMG_SIZE = 640
CONF_THRESHOLD = 0.15      # 裁切/IoU/Dice 用
AP_CONF = 0.001            # 算 mAP 用，不要改（Ultralytics val 預設）
CROP_PADDING_RATIO = 0.01
IOU_MATCH_THRESHOLD = 0.3

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def yolo_to_corners(cx, cy, w, h):
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def box_inter(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    return max(0.0, xB - xA) * max(0.0, yB - yA)


def compute_iou(boxA, boxB):
    inter_area = box_inter(boxA, boxB)
    union = box_area(boxA) + box_area(boxB) - inter_area
    return 0.0 if union <= 0 else inter_area / union


def compute_ap(recall, precision):
    """Ultralytics / COCO 101 點內插（與 B2 相同）。"""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(np.interp(x, mrec, mpre), x))


def image_box_map50_95(pred_boxes, pred_confs, gt_boxes):
    """單張圖的 Box mAP50-95（邏輯同 B2 的 image_map50_95，只是 mask 換成框）。"""
    if not gt_boxes:
        return float("nan")
    if not pred_boxes:
        return 0.0
    order = np.argsort(-np.asarray(pred_confs))
    iou = np.array([[compute_iou(pred_boxes[k], g) for g in gt_boxes] for k in order])
    n_gt = len(gt_boxes)
    aps = []
    for t in IOU_THRESHOLDS:
        matched = np.zeros(n_gt, dtype=bool)
        tp = np.zeros(len(order))
        for i in range(len(order)):
            cand = np.where((iou[i] >= t) & ~matched)[0]
            if cand.size:
                matched[cand[np.argmax(iou[i, cand])]] = True
                tp[i] = 1
        tpc, fpc = np.cumsum(tp), np.cumsum(1 - tp)
        aps.append(compute_ap(tpc / n_gt, tpc / (tpc + fpc)))
    return float(np.mean(aps))


def load_det_labels(label_path):
    """讀取YOLO detection label，回傳 list of (x1,y1,x2,y2) 正規化座標，每行一顆牙。
    格式不是5個數字的行直接報錯，避免把pose/seg格式靜默讀錯。"""
    boxes = []
    with open(label_path, "r") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            parts = list(map(float, line.split()))
            if len(parts) != 5:
                raise ValueError(f"❌ {label_path.name} 第{line_no}行有{len(parts)}個數字，"
                                 f"不是detection格式(class cx cy w h)")
            boxes.append(yolo_to_corners(*parts[1:5]))
    return boxes


def crop_and_save(image, chosen_box_corners, out_path, padding_ratio):
    """回傳實際裁切像素座標(x1,y1,x2,y2)。"""
    h, w = image.shape[:2]

    x1, y1, x2, y2 = chosen_box_corners
    box_w, box_h = x2 - x1, y2 - y1
    x1 -= box_w * padding_ratio
    x2 += box_w * padding_ratio
    y1 -= box_h * padding_ratio
    y2 += box_h * padding_ratio
    x1, y1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
    x2, y2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))

    px1, py1, px2, py2 = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
    if px2 <= px1 or py2 <= py1:
        return None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), image[py1:py2, px1:px2])
    return px1, py1, px2, py2


def crop_all_detections(model, img_path, out_root):
    """沒有 label 時：偵測到的每一顆牙都裁，依框中心 x 由左到右編號。"""
    image = cv2.imread(str(img_path))
    if image is None:
        return [{"圖片檔名": img_path.name, "狀態": "❌ 圖片讀取失敗，跳過"}]

    pred = model.predict(source=str(img_path), imgsz=IMG_SIZE, conf=CONF_THRESHOLD,
                         save=False, verbose=False)[0]
    if pred.boxes is None or len(pred.boxes) == 0:
        return [{"圖片檔名": img_path.name, "偵測到牙齒數": 0,
                 "狀態": "❌ 無label且偵測器沒抓到任何牙齒，跳過"}]

    boxes = pred.boxes.xyxyn.cpu().numpy().tolist()
    confs = pred.boxes.conf.cpu().numpy().tolist()
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][0] + boxes[i][2])

    recs = []
    for d_idx, i in enumerate(order):
        record = {
            "圖片檔名": img_path.name,
            "牙齒編號(label第幾行,從0起)": f"d{d_idx}",
            "該圖GT牙齒數": None,
            "偵測到牙齒數": len(boxes),
            "偵測信心度": round(confs[i], 3),
            "狀態": "🔍 無label，純偵測裁切",
        }
        out_path = out_root / f"{img_path.stem}_d{d_idx}{img_path.suffix}"
        crop_px = crop_and_save(image, tuple(boxes[i]), out_path, CROP_PADDING_RATIO)
        if crop_px is None:
            record["狀態"] += " | ❌ 裁切失敗(座標異常)"
            recs.append(record)
            continue
        px1, py1, px2, py2 = crop_px
        record.update({"裁切檔名": out_path.name, "裁切檔案路徑": str(out_path),
                       "裁切像素座標_x1": px1, "裁切像素座標_y1": py1,
                       "裁切像素座標_x2": px2, "裁切像素座標_y2": py2})
        recs.append(record)
    return recs


def process_images(model):
    root = Path(INPUT_DIR)
    if not root.exists():
        raise FileNotFoundError(f"❌ 找不到 {root}，請確認 INPUT_DIR")
    # 有 images/ 子資料夾就用它，否則圖片直接放在 INPUT_DIR
    img_dir = root / "images" if (root / "images").is_dir() else root
    lbl_dir = root / "labels" if (root / "labels").is_dir() else img_dir

    records = []
    img_rows = []          # 逐張指標
    out_root = Path(CROPPED_OUTPUT_DIR)
    img_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not img_paths:
        raise FileNotFoundError(f"❌ {img_dir} 底下沒有任何圖片")
    n_with_label = sum((lbl_dir / (p.stem + ".txt")).exists() for p in img_paths)
    print(f"\n=== 圖片來源：{img_dir}  label來源：{lbl_dir} ===")
    print(f"=== 共 {len(img_paths)} 張，有label {n_with_label} 張，"
          f"無label(純偵測模式) {len(img_paths) - n_with_label} 張 ===")

    for img_path in img_paths:
        label_path = lbl_dir / (img_path.stem + ".txt")
        if not label_path.exists():
            records.extend(crop_all_detections(model, img_path, out_root))
            continue

        gt_boxes = load_det_labels(label_path)
        if not gt_boxes:
            records.append({"圖片檔名": img_path.name, "狀態": "❌ 標註檔是空的，跳過"})
            continue

        image = cv2.imread(str(img_path))
        if image is None:
            records.append({"圖片檔名": img_path.name, "狀態": "❌ 圖片讀取失敗，跳過"})
            continue
        H, W = image.shape[:2]

        # 用 AP_CONF 推論一次：全部拿去算 mAP，≥CONF_THRESHOLD 的才拿去配對/裁切
        pred = model.predict(source=str(img_path), imgsz=IMG_SIZE, conf=AP_CONF,
                             save=False, verbose=False)[0]
        if pred.boxes is None or len(pred.boxes) == 0:
            all_boxes, all_confs = [], []
        else:
            all_boxes = [tuple(c) for c in pred.boxes.xyxyn.cpu().numpy().tolist()]
            all_confs = pred.boxes.conf.cpu().numpy().tolist()
        candidate_corners = [b for b, c in zip(all_boxes, all_confs) if c >= CONF_THRESHOLD]

        map_val = image_box_map50_95(all_boxes, all_confs, gt_boxes)
        img_rows.append({"圖片檔名": img_path.name, "影像尺寸": f"{W}x{H}",
                         "GT數": len(gt_boxes), "偵測數(conf≥門檻)": len(candidate_corners),
                         "Box_mAP50-95": round(map_val, 4)})

        for t_idx, gt_corners in enumerate(gt_boxes):
            record = {
                "圖片檔名": img_path.name,
                "牙齒編號(label第幾行,從0起)": t_idx,
                "該圖GT牙齒數": len(gt_boxes),
                "偵測到牙齒數": len(candidate_corners),
            }
            gt_px = box_area(gt_corners) * W * H

            if not candidate_corners:
                record["最佳IoU"] = None
                record["狀態"] = "⚠️ 偵測器沒抓到任何牙齒，退回用GT框裁切"
                chosen_corners = gt_corners
                iou_val, dice_val, inter_px, pred_px = 0.0, 0.0, 0.0, 0.0
            else:
                ious = [compute_iou(gt_corners, c) for c in candidate_corners]
                best_idx = max(range(len(ious)), key=lambda i: ious[i])
                iou_val = ious[best_idx]
                best_box = candidate_corners[best_idx]
                inter_px = box_inter(gt_corners, best_box) * W * H
                pred_px = box_area(best_box) * W * H
                dice_val = 2 * inter_px / (pred_px + gt_px) if (pred_px + gt_px) else 0.0
                record["最佳IoU"] = round(iou_val, 3)
                if iou_val < IOU_MATCH_THRESHOLD:
                    record["狀態"] = (f"⚠️ 最佳IoU只有{iou_val:.3f}(<{IOU_MATCH_THRESHOLD})，"
                                      f"退回用GT框裁切")
                    chosen_corners = gt_corners
                else:
                    record["狀態"] = "✅ 配對成功，使用偵測器框裁切"
                    chosen_corners = best_box

            # 指標欄位（沒偵測到 → IoU = Dice = 0）
            record["Box_IoU"] = round(iou_val, 4)
            record["Box_Dice"] = round(dice_val, 4)
            record["交集px"] = round(inter_px, 1)
            record["預測px"] = round(pred_px, 1)
            record["GTpx"] = round(gt_px, 1)

            out_path = out_root / f"{img_path.stem}_t{t_idx}{img_path.suffix}"
            crop_px = crop_and_save(image, chosen_corners, out_path, CROP_PADDING_RATIO)
            if crop_px is None:
                record["狀態"] += " | ❌ 裁切失敗(座標異常)"
                records.append(record)
                continue

            px1, py1, px2, py2 = crop_px
            record["裁切檔名"] = out_path.name
            record["裁切檔案路徑"] = str(out_path)
            # 裁切偏移，之後把裁切圖座標換回整張X光座標用：x_orig = x_crop + x1
            record["裁切像素座標_x1"] = px1
            record["裁切像素座標_y1"] = py1
            record["裁切像素座標_x2"] = px2
            record["裁切像素座標_y2"] = py2
            records.append(record)

    df = pd.DataFrame(records)
    idf = pd.DataFrame(img_rows)
    with pd.ExcelWriter(CROP_MANIFEST_XLSX, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="逐顆裁切明細", index=False)
        if not idf.empty:
            idf.to_excel(w, sheet_name="逐張指標", index=False)

    status_col = df["狀態"] if "狀態" in df.columns else pd.Series(dtype=str)
    n_crops = df["裁切檔名"].notna().sum() if "裁切檔名" in df.columns else 0
    print(f"\n=======================================================")
    print(f"✨ 裁切完成！{len(img_paths)} 張圖 → 共輸出 {n_crops} 張單顆牙圖")
    print(f"   ✅ 配對成功並用偵測框裁切: {status_col.str.startswith('✅').sum()} 顆")
    print(f"   ⚠️ 退回用GT框裁切: {status_col.str.contains('退回', na=False).sum()} 顆 👈 建議人工複查")
    print(f"   🔍 無label純偵測裁切: {status_col.str.startswith('🔍').sum()} 顆")
    print(f"   ❌ 跳過/失敗: {status_col.str.contains('❌', na=False).sum()} 列")
    print(f"📍 裁切後圖片: {CROPPED_OUTPUT_DIR}/")
    print(f"📍 明細與品質檢查: {CROP_MANIFEST_XLSX}")

    # ---- test 指標（仿 B2）----
    if idf.empty or "Box_IoU" not in df.columns:
        print("⚠️ 沒有任何有 label 的圖，無法算指標")
        print(f"=======================================================")
        return
    t = df.dropna(subset=["Box_IoU"])
    iou, dice, m = t["Box_IoU"], t["Box_Dice"], idf["Box_mAP50-95"]
    i, p, g = t["交集px"].sum(), t["預測px"].sum(), t["GTpx"].sum()
    p_iou, p_dice = i / (p + g - i), 2 * i / (p + g)
    n_hit = int((iou >= 0.5).sum())
    n_low = len(t) - n_hit

    print(f"\n----- test 指標（{len(idf)} 張有label，{len(t)} 顆GT牙）-----")
    print(f"每張平均偵測數(conf≥{CONF_THRESHOLD})：{idf['偵測數(conf≥門檻)'].mean():.2f}"
          f"（每張平均GT數 {idf['GT數'].mean():.2f}）")
    print(f"逐張 Box mAP50-95 平均：{m.mean():.4f}（中位數 {m.median():.4f}）")
    print(f"逐顆 Box IoU  平均：{iou.mean():.4f}"
          f"（中位數 {iou.median():.4f}，最差 {iou.min():.4f}）")
    print(f"逐顆 Box Dice 平均：{dice.mean():.4f}"
          f"（中位數 {dice.median():.4f}，最差 {dice.min():.4f}）")
    print(f"整體(pooled) IoU / Dice：{p_iou:.4f} / {p_dice:.4f}")
    print(f"偵測召回率(IoU≥0.5)：{n_hit}/{len(t)} = {n_hit / len(t):.4f}")
    if n_low:
        print(f"⚠️ IoU < 0.5：{n_low} 顆（漏抓或框偏，請看 Excel）")
    print(f"⚠️ 逐張平均 ≠ model.val() 的整體 mAP")
    print(f"=======================================================")


def main():
    if not Path(WEIGHTS_PATH).exists():
        raise FileNotFoundError(f"❌ 找不到 {WEIGHTS_PATH}，請先跑 A2a_train_tooth_detector_yolov11.py")
    process_images(YOLO(WEIGHTS_PATH))


if __name__ == "__main__":
    main()
