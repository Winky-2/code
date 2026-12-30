# 根管工作長度智慧估測系統 — GUI v4 nano（nnU-Net 版）

整張根尖 X 光 → 點選目標牙 → 估測工作長度。分割模型由 YOLO11n-seg 換成 **nnU-Net 2D**，
影像不再做 top-hat；GPR 也換成用 nnU-Net 量測值訓練的版本（特徵：長邊正規化長度 + 年齡 + 性別）。

## 流程
整張 X 光 → YOLO11n 牙齒偵測 → 點選目標牙 → 裁切（padding 1%）→ 上下補 10% 黑邊、letterbox 640
→ nnU-Net 2D 分割 → PCA 長軸量測 → 長邊正規化（× 1200 ÷ 整張長邊）→ GPR → −0.5 mm

## 檔案（執行時需要的全部在這層）
| 檔案 | 用途 |
|---|---|
| `server.py` | 啟動 GUI（本機網頁，離線可用） |
| `pipeline.py` | 單張推論流程與所有設定 |
| `nnunet_seg.py` | nnU-Net 推論器（推論與後處理逐字抽自訓練腳本 `B1a_train_nnunet.py`） |
| `gpr_core.py`、`gpr_model.json` | GPR 數學與模型（像素長度 + 年齡 + 性別） |
| `records.py` | 病例紀錄寫入 `records/分析紀錄.xlsx` |
| `static/index.html` | 介面 |
| `detector.pt` | YOLO11n 牙齒偵測器 |
| `config.json` | nnU-Net 訓練時產生的設定（邊界帶寬度、trainer 名稱、模型資料夾） |
| `nnUNet_results/…/plans.json`、`dataset.json`、`fold_0/checkpoint_best.pth` | nnU-Net 模型（約 264 MB） |
| `examples/` | 去識別化的**整張** X 光，介面一鍵載入 |
| `compare_run.py` | PC 與 Jetson 對照 |
| `setup_jetson.sh`、`install_shortcut.sh`、`start_gui.sh` | Jetson 安裝、桌面捷徑、啟動 |
| `requirements.txt` | PC 的套件清單 |

`用不到的檔案/` 不用搬到板子：
- `舊專案_yolo11n-seg/`：舊版（YOLO11n-seg + top-hat）的 GPR、對照結果、改動前的程式與舊紀錄
- `新專案_GPR來源與訓練紀錄/`：GPR 的訓練 Excel、匯出腳本、nnU-Net 訓練腳本與訓練紀錄
- `其他/`：重複的權重檔、舊的安裝紀錄

## PC 執行（PowerShell）
```powershell
python -m pip install -r requirements.txt
python server.py
```
第一次啟動時，`nnunet_seg.py` 會在 nnunetv2 套件裡補上訓練用的 trainer 類別
（`config.json` 的 `TRAINER`，目前是 `nnUNetTrainer_segx_e150`），之後不會再寫。

## 已對齊訓練資料的設定（改之前先確認訓練端也改了）
- 前處理：無。nnU-Net 用 `padded_train-308`（裁切後補邊 letterbox、沒做 top-hat）訓練
- letterbox：`PAD_TB_RATIO = 0.10`、`OUT_SIZE = 640`
- 分割：`SEG_CONF = 0.15`、`REMOVE_FRAGMENTS = True`；邊界帶 `BORDER_PX` 讀 `config.json`
- 長度換算：`LENGTH_SCALE_MODE = "b3_original"`（= letterbox 長度 × max(裁切寬, 裁切高) ÷ 640；
  與訓練 Excel 的「縮放比scale」逐筆相同）
- GPR：squaredexponential + linear basis；特徵 = 像素長度（長邊正規化）、年齡、性別（M=1、F=0）；輸出再 −0.5 mm
- 要不要輸入性別由 `gpr_model.json` 的 `use_sex` 決定，介面會自動顯示或隱藏性別欄

## 重新產生 gpr_model.json
到 `用不到的檔案/新專案_GPR來源與訓練紀錄/`：
- MATLAB：執行 `C1_export_final_gpr.m`（首選；nnU-Net 版尚未在 MATLAB 實機跑過）
- Python：`python fit_gpr.py`（會先重跑 5 摺，與 MATLAB 的 k-fold 預測逐筆比對，差 > 0.001 mm 就不匯出）

把產生的 `gpr_model.json` 複製到本資料夾覆蓋。目前這份是 `fit_gpr.py` 產生的。

## 展示用測試圖
| 檔案 | 目標牙 | GT (mm) | 年齡 | 性別 |
|---|---|---|---|---|
| 001 | #2 | 23 | 17 | 男 |
| 015 | #3 | 19.5 | 18 | 男 |
| 020 | #1 | 22.5 | 36 | 女 |

這三張是舊模型時挑的。換成 nnU-Net + 新 GPR 後，001 與 020 的誤差約 1.5 mm，
要展示誤差小的案例需要重新挑圖。

## Jetson Orin Nano（JetPack 6.2）
在板子的終端機執行（bash，先 cd 到本資料夾）：
```bash
bash setup_jetson.sh --nnunet-only 2>&1 | tee setup_nnunet_log.txt   # 板子已裝過 PyTorch/Ultralytics 時
# 全新的板子改用：bash setup_jetson.sh 2>&1 | tee setup_log.txt
python3 server.py
```
- 驗證輸出的 `CUDA 可用` 要是 True；變成 False 代表 PyTorch 被換成 CPU 版，重跑完整的 `setup_jetson.sh`。
- 介面右上角的裝置應顯示 GPU 名稱。
- nnU-Net 用 PyTorch 推論，沒有轉 TensorRT；`pipeline.py` 的 `BACKEND` 只影響偵測器，預設 `"pt"`。
  要用 `"engine"` 得先在板子上把**新的** `detector.pt` 轉成 `detector.engine`（板子上舊的 engine 是舊偵測器）。
- 「開啟 Excel」只支援 Windows，板子上改按「下載紀錄表」。
- `records/` 可能含病患影像，不要搬到板子以外的地方。

## PC 與板子對照（compare_run.py）
每個項目寫成「影像路徑:年齡:性別」：
```powershell
# PC（PowerShell）
python compare_run.py examples\001.jpg:17:M examples\015.jpg:18:M examples\020.jpg:36:F -o pc.json
```
```bash
# 板子（bash）
python3 compare_run.py examples/001.jpg:17:M examples/015.jpg:18:M examples/020.jpg:36:F -o jetson.json
```
```powershell
# 把 jetson.json 拿回 PC 後
python compare_run.py --diff pc.json jetson.json
```
JSON 只有數值，沒有影像。
