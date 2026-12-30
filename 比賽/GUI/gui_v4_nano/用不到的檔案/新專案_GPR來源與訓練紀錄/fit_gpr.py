#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
fit_gpr.py — 沒有 MATLAB 時，用 Python 在「全部資料」訓練一次 GPR，匯出 gpr_model.json 給 GUI
===============================================================
做的事跟 C1_export_final_gpr.m 相同：特徵 = 像素長度(長邊正規化) + 年齡 + 性別(M=1)，
手動標準化後用 gpr_core.fit 最大化邊際概似(SE kernel + linear basis)。

驗證：預設會先用訓練 Excel 的「折數fold」重跑 5 摺，跟 MATLAB 的
「預測結果與評估指標_kfold_GPR_…_年齡性別.xlsx」逐筆比對 out-of-fold 預測；
差超過 1e-3 mm 就停下來不匯出(代表 Python 與 fitrgp 找到的不是同一個解)。

用法(PowerShell，在本資料夾執行；gpr_core.py 在上兩層的 GUI 資料夾)：
    python fit_gpr.py
產出：gpr_model.json → 複製到 GUI 資料夾(tooth_gui_v4_nano)覆蓋舊檔。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for d in (HERE, *HERE.parents[:3]):                      # 找 gpr_core.py(本資料夾或上層的 GUI 資料夾)
    if (d / "gpr_core.py").exists():
        sys.path.insert(0, str(d))
        break
import gpr_core as G                                     # noqa: E402

# ==================== 設定(與 C1_export_final_gpr.m 一致) ====================
METHOD = "mask幾何_長邊正規化"
SOURCE = f"根管填充物像素長度_已配對_nnunet_{METHOD}.xlsx"
KFOLD_XLSX = f"預測結果與評估指標_kfold_GPR_nnunet_{METHOD}_年齡性別.xlsx"   # 沒有就略過比對
USE_AGE = True
USE_SEX = True                                           # 性別編碼 M=1、F=0
KERNEL = "squaredexponential"
BASIS = "linear"
OUT_JSON = "gpr_model.json"
TOL_MM = 1e-3
# ===========================================================================


def load():
    df = pd.read_excel(HERE / SOURCE)
    cols, feats = [df["像素長度"].astype(float)], ["像素長度"]
    if USE_AGE:
        cols.append(pd.to_numeric(df["年齡"], errors="coerce"))
        feats.append("年齡")
    if USE_SEX:
        s = df["性別"].astype(str).str.strip().str.upper()
        cols.append(s.map({"M": 1.0, "F": 0.0}))
        feats.append("性別(M=1)")
    X = np.column_stack(cols)
    y = pd.to_numeric(df["填充物長度(mm)"], errors="coerce").to_numpy(float)
    ok = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
    return df[ok].reset_index(drop=True), X[ok], y[ok], feats


def standardize(X):
    mu, sg = X.mean(axis=0), X.std(axis=0, ddof=1)
    sg[sg == 0] = 1
    return mu, sg


def check_against_matlab(df, X, y):
    p = HERE / KFOLD_XLSX
    if not p.exists() or "折數fold" not in df:
        print(f"ℹ️  找不到 {KFOLD_XLSX} 或沒有 折數fold 欄，略過與 MATLAB 的比對")
        return None
    ref = pd.read_excel(p, sheet_name="所有牙齒預測結果").set_index("檔名")["模型預測_mm"]
    fold = df["折數fold"].to_numpy()
    pred = np.zeros(len(y))
    for k in sorted(set(fold)):
        te = fold == k
        mu, sg = standardize(X[~te])
        r = G.fit((X[~te] - mu) / sg, y[~te], KERNEL, BASIS)
        m = G.Predictor((X[~te] - mu) / sg, y[~te], KERNEL, BASIS, r["theta"], r["sigma"], r["beta"], mu, sg)
        pred[te] = m.predict(X[te])[0]
    diff = float(np.abs(pred - ref.reindex(df["圖片檔名"]).to_numpy()).max())
    mae = float(np.abs(pred - y).mean())
    print(f"5 摺 out-of-fold：Python MAE = {mae:.4f} mm；與 MATLAB 逐筆最大差 = {diff:.2e} mm")
    if not diff <= TOL_MM:
        raise SystemExit(f"❌ 與 MATLAB 的 k-fold 預測差超過 {TOL_MM} mm，不匯出。請改用 C1_export_final_gpr.m")
    return {"oof_mae_mm": round(mae, 4), "max_abs_diff_vs_matlab_mm": diff}


def main():
    df, X, y, feats = load()
    cv = check_against_matlab(df, X, y)
    mu, sg = standardize(X)
    Xn = (X - mu) / sg
    r = G.fit(Xn, y, KERNEL, BASIS)
    m = G.Predictor(Xn, y, KERNEL, BASIS, r["theta"], r["sigma"], r["beta"], mu, sg)
    idx = sorted(set(np.round(np.linspace(0, len(y) - 1, min(5, len(y)))).astype(int)))
    mean, sd = m.predict(X[idx])
    S = {"kind": "gpr", "trained_by": "python gpr_core.fit", "method": METHOD,
         "normalized": "長邊正規化" in METHOD, "use_age": USE_AGE, "use_sex": USE_SEX, "features": feats,
         "kernel": KERNEL, "basis": BASIS, "n": int(len(y)),
         "mu": mu.tolist(), "sg": sg.tolist(), "Xn": Xn.tolist(), "y": y.tolist(),
         "theta": np.ravel(r["theta"]).tolist(), "sigma": r["sigma"], "beta": np.ravel(r["beta"]).tolist(),
         "feat_range": [float(X[:, 0].min()), float(X[:, 0].max())],
         "selftest": [{"x": X[i].tolist(), "mean": float(a), "sd": float(b)} for i, a, b in zip(idx, mean, sd)],
         "source": SOURCE}
    if USE_AGE:
        S["age_range"] = [float(X[:, 1].min()), float(X[:, 1].max())]
    if cv:
        S["cv"] = cv
    (HERE / OUT_JSON).write_text(json.dumps(S, ensure_ascii=False), encoding="utf-8")
    print(f"✅ 已寫出 {OUT_JSON}（n={len(y)}，特徵 {' + '.join(feats)}）")
    print(f"   σL={np.round(r['theta'][:-1], 4)}  σf={r['theta'][-1]:.4f}  σn={r['sigma']:.4f}  β={np.round(r['beta'], 4)}")
    print("   把它複製到 GUI 資料夾覆蓋舊的 gpr_model.json；啟動時會自動跑 selftest。")


if __name__ == "__main__":
    main()
