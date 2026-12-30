#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
nnunet_seg.py — nnU-Net 2D 牙齒分割的推論器(GUI / Jetson 用)
===============================================================
pipeline.py 的 get_seg() 會呼叫本檔的 load()。

「逐字複製區」的函式與類別是從訓練腳本 B1a_train_nnunet.py 原封不動抽出來的
(imread_rgb / pick_device / run_dir_of / read_cfg / mask_to_xy / SegxModel /
NNUNetSeg / build_backend)，推論與後處理跟跑 B2/B3、產生 GPR 訓練資料時完全相同。
要改推論邏輯請回去改 B1a 再重新抽，不要只改這裡。

需要的檔案(都在本資料夾)：
    config.json                                   訓練時產生(BORDER_PX、TRAINER、NNUNET_MODEL_DIR…)
    <NNUNET_MODEL_DIR>/plans.json、dataset.json
    <NNUNET_MODEL_DIR>/fold_0/checkpoint_best.pth  實際載入的權重
套件：nnunetv2(PC：pip install nnunetv2；Jetson：bash setup_jetson.sh --nnunet-only)

nnU-Net 載入 checkpoint 時會到 nnunetv2 套件裡找訓練用的 trainer 類別
(config.json 的 TRAINER，例如 nnUNetTrainer_segx_e150)。新機器上沒有這個檔，
ensure_trainer() 會自動補寫一份(內容同 B1a 的 write_trainer)。
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config.json"
ARCH = "segx_nnunet2d"


def checkpoint_path(config=CONFIG):
    """實際會被載入的權重檔(給 /api/status 顯示與檢查用)。"""
    cfg = read_cfg(config)
    if not cfg:
        return Path(config)
    return run_dir_of(config) / cfg["NNUNET_MODEL_DIR"] / "fold_0" / "checkpoint_best.pth"


def ensure_trainer(cfg):
    """nnunetv2 套件裡沒有訓練用的 trainer 類別時補寫一份(只影響這台機器的 nnunetv2)。"""
    import inspect

    import nnunetv2
    import torch
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    name = cfg["TRAINER"]
    dst = Path(nnunetv2.__file__).parent / "training" / "nnUNetTrainer" / f"{name}.py"
    if dst.exists():
        return
    params = list(inspect.signature(nnUNetTrainer.__init__).parameters.values())[1:]

    def fmt(p):
        if p.default is inspect.Parameter.empty:
            return p.name
        d = p.default
        return f"{p.name}=" + (f"torch.device('{d.type}')" if isinstance(d, torch.device) else repr(d))

    code = ("import torch\n"
            "from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring "
            "import nnUNetTrainerNoMirroring\n\n\n"
            f"class {name}(nnUNetTrainerNoMirroring):\n"
            f'    """由 nnunet_seg.py 自動產生(推論用)：不翻轉、num_epochs={cfg["EPOCHS"]}"""\n\n'
            f"    def __init__(self, {', '.join(fmt(p) for p in params)}):\n"
            f"        super().__init__({', '.join(p.name for p in params)})\n"
            f"        self.num_epochs = {cfg['EPOCHS']}\n")
    try:
        dst.write_text(code, encoding="utf-8")
    except OSError as e:
        raise RuntimeError(f"nnU-Net 需要 trainer 檔 {dst}，但寫不進去({e})。\n"
                           f"請用有權限的帳號建立該檔，內容：\n{code}") from e
    print(f"🧩 已補上 nnU-Net trainer：{dst}")


def load(config=CONFIG, device=None):
    """回傳 SegxModel；用法同 Ultralytics：model.predict(bgr, imgsz=…, conf=…)[0]。"""
    config = Path(config)
    cfg = read_cfg(config)
    if not cfg:
        raise FileNotFoundError(f"找不到或讀不懂 {config}(nnU-Net 訓練資料夾裡的 config.json)")
    ckpt = checkpoint_path(config)
    for p in (ckpt, ckpt.parents[1] / "plans.json", ckpt.parents[1] / "dataset.json"):
        if not p.exists():
            raise FileNotFoundError(f"找不到 nnU-Net 模型檔 {p}")
    try:
        import nnunetv2  # noqa: F401
    except ImportError as e:
        raise ImportError("沒有安裝 nnunetv2。PC：python -m pip install nnunetv2；"
                          "Jetson：bash setup_jetson.sh --nnunet-only") from e
    ensure_trainer(cfg)
    return SegxModel(config, device)


# ######################################################################
# 逐字複製區(來源：B1a_train_nnunet.py，不要在這裡改)
# ######################################################################

def imread_rgb(path):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"讀不到影像：{path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def pick_device(device=None):
    import torch
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def run_dir_of(path):
    p = Path(path)
    return p if p.is_dir() else p.parent


def read_cfg(path):
    c = run_dir_of(path) / "config.json"
    if not c.exists():
        return None
    try:
        return json.loads(c.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None


def mask_to_xy(mask):
    """二值 mask → 多邊形 (N,2)。多個連通區依面積大到小串接（同 _maskrcnn_common），
    B2/B3 的 REMOVE_FRAGMENTS 才會跟 YOLO 時一樣生效。"""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = [c for c in cs if len(c) >= 3]
    if not cs:
        return None
    cs.sort(key=cv2.contourArea, reverse=True)
    return np.concatenate([c.reshape(-1, 2) for c in cs]).astype(np.float32)


class SegxModel:
    """model.predict(source=..., imgsz=..., conf=...)[0] → .orig_shape / .masks.xy / .boxes.conf/.xyxy"""

    def __init__(self, path, device=None):
        self.cfg = read_cfg(path)
        self.backend = build_backend(path, device)
        print(f"🔁 segx 轉接：{path}（{self.cfg['ARCH']}）")

    def predict(self, source, imgsz=None, conf=0.25, save=False, verbose=False, **_):
        img = source if isinstance(source, np.ndarray) else imread_rgb(source)
        if isinstance(source, np.ndarray):
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)          # Ultralytics 慣例：陣列是 BGR
        H, W = img.shape[:2]
        masks, scores = self.backend.predict_instances(img, float(conf))
        polys, confs, boxes = [], [], []
        for m, s in zip(masks, scores):
            xy = mask_to_xy(m)
            if xy is None:
                continue
            polys.append(xy)
            confs.append(float(s))
            boxes.append([xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()])
        return [SimpleNamespace(
            orig_shape=(H, W),
            masks=SimpleNamespace(xy=polys) if polys else None,
            boxes=SimpleNamespace(conf=np.asarray(confs, np.float32),
                                  xyxy=np.asarray(boxes, np.float32).reshape(-1, 4)))]


class NNUNetSeg:
    """標籤：0 背景 / 1 牙齒內部 / 2 牙齒邊界帶（寬 BORDER_PX）。
    推論：類別 1 的連通區 = 一顆牙 → 往外膨脹 BORDER_PX（限制在前景內）補回邊界。
    分數 = 該區前景機率平均（給 mAP 排序用；跟 YOLO conf 不是同一種量）。"""

    def __init__(self, cfg, work_dir, device=None):
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        self.border = int(cfg["BORDER_PX"])
        self.min_area = int(cfg.get("MIN_INST_AREA", 50))
        dev = torch.device(pick_device(device))
        self.p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                                 perform_everything_on_device=dev.type == "cuda",
                                 device=dev, verbose=False, verbose_preprocessing=False,
                                 allow_tqdm=False)
        self.p.initialize_from_trained_model_folder(str(Path(work_dir) / cfg["NNUNET_MODEL_DIR"]),
                                                    use_folds=(0,),
                                                    checkpoint_name="checkpoint_best.pth")

    def predict_instances(self, img_rgb, conf, key=None):
        g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)[None, None]
        seg, prob = self.p.predict_single_npy_array(g, {"spacing": [999.0, 1.0, 1.0]},
                                                    None, None, True)
        seg, prob = seg[0], prob[:, 0]
        fg = seg > 0
        pfg = prob[1:].sum(0)
        n, lab = cv2.connectedComponents((seg == 1).astype(np.uint8), connectivity=8)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.border + 1,) * 2)
        masks, scores = [], []
        for i in range(1, n):
            comp = lab == i
            if comp.sum() < self.min_area:
                continue
            inst = cv2.dilate(comp.astype(np.uint8), k).astype(bool) & fg
            s = float(pfg[inst].mean())
            if s >= conf:
                masks.append(inst)
                scores.append(s)
        return masks, np.asarray(scores)


def build_backend(path, device=None):
    """nnU-Net 推論器：讀 WORK_DIR/config.json + weights_ready.pt。"""
    cfg = read_cfg(path)
    if not cfg or cfg.get("ARCH") != ARCH:
        raise ValueError(f"{path} 不是 {ARCH} 的權重（WORK_DIR 裡要有 config.json）")
    return NNUNetSeg(cfg, run_dir_of(path), device)
