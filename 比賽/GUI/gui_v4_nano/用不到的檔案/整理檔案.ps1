# 整理檔案.ps1 — 把 tooth_gui_v4_nano 裡執行時用不到的檔案搬進「用不到的檔案」
# 用法（PowerShell）：
#   powershell -ExecutionPolicy Bypass -File "F:\tooth_gui_v4_nano\整理檔案.ps1"
# 只會「移動」與「改名」，不會刪除任何檔案；可以重複執行（已搬過的會略過）。
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $root

$unused = Join-Path $root '用不到的檔案'
$old    = Join-Path $unused '舊專案_yolo11n-seg'
$new    = Join-Path $unused '新專案_GPR來源與訓練紀錄'
$other  = Join-Path $unused '其他'
$nn     = 'nnUNet_results\Dataset501_ToothSeg\nnUNetTrainer_segx_e150__nnUNetPlans__2d'

function Move-To([string]$src, [string]$dstDir, [string]$newName = '') {
    if (-not (Test-Path -LiteralPath $src)) {
        Write-Host "  略過（找不到，可能已搬過）：$src" -ForegroundColor DarkGray
        return
    }
    New-Item -ItemType Directory -Force -Path $dstDir | Out-Null
    $name = if ($newName) { $newName } else { Split-Path -Leaf $src }
    $dst = Join-Path $dstDir $name
    if (Test-Path -LiteralPath $dst) {
        Write-Host "  略過（目的地已有同名項目）：$src" -ForegroundColor Yellow
        return
    }
    Move-Item -LiteralPath $src -Destination $dst
    Write-Host "  已搬：$src  →  $($dstDir.Substring($root.Length + 1))"
}

Write-Host '== 1. 偵測器檔名修正（dectector.pt → detector.pt）=='
if ((Test-Path -LiteralPath 'dectector.pt') -and -not (Test-Path -LiteralPath 'detector.pt')) {
    Rename-Item -LiteralPath 'dectector.pt' -NewName 'detector.pt'
    Write-Host '  已改名：dectector.pt → detector.pt'
} elseif (Test-Path -LiteralPath 'detector.pt') {
    Write-Host '  detector.pt 已存在' -ForegroundColor DarkGray
} else {
    Write-Host '  ⚠ 找不到 dectector.pt 也找不到 detector.pt，請自行放入偵測器權重' -ForegroundColor Red
}

Write-Host '== 2. 舊專案（YOLO11n-seg + top-hat）=='
Move-To 'jetson_engine.json' $old                      # 舊模型在板子上的對照結果
Move-To 'C1_export_final_gpr.m' $old                  # 舊版(11n_tophat)的 GPR 匯出腳本；nnU-Net 版在「新專案」資料夾
Move-To 'records' $old 'records_舊模型的紀錄'           # 舊模型產生的病例紀錄與結果圖

Write-Host '== 3. 新專案，但執行時用不到（GPR 來源、nnU-Net 訓練）=='
Move-To '根管填充物像素長度_已配對_nnunet_mask幾何_長邊正規化.xlsx' $new
Move-To '預測結果與評估指標_kfold_GPR_nnunet_mask幾何_長邊正規化_年齡性別.xlsx' $new
Move-To 'B1a_train_nnunet.py' $new                     # 訓練腳本；推論部分已抽到 nnunet_seg.py
Move-To 'nnUNetTrainer_segx_e250.py' $new              # 250 epoch 的 trainer，與這份 e150 權重不符
$log = Join-Path $new 'nnUNet訓練紀錄'
Move-To (Join-Path $nn 'dataset_fingerprint.json') $log
Move-To (Join-Path $nn 'fold_0\debug.json') $log
Move-To (Join-Path $nn 'fold_0\progress.png') $log
Move-To (Join-Path $nn 'fold_0\validation') $log
Get-ChildItem -LiteralPath (Join-Path $nn 'fold_0') -Filter 'training_log_*.txt' -ErrorAction SilentlyContinue |
    ForEach-Object { Move-To $_.FullName.Substring($root.Length + 1) $log }

Write-Host '== 4. 其他 =='
Move-To 'segment.pt' $other                            # 與 checkpoint_best.pth 完全相同(SHA-256 一致)的重複檔
Move-To 'setup_log.txt' $other                         # 舊的板子安裝紀錄
Get-ChildItem -LiteralPath $root -Directory -Filter '__pycache__' -ErrorAction SilentlyContinue |
    ForEach-Object { Move-To $_.Name $other }

Write-Host '== 5. 檢查執行需要的檔案 =='
$need = @('server.py', 'pipeline.py', 'nnunet_seg.py', 'gpr_core.py', 'gpr_model.json', 'records.py',
          'compare_run.py', 'requirements.txt', 'README.md', 'setup_jetson.sh', 'install_shortcut.sh',
          'start_gui.sh', 'detector.pt', 'config.json', 'static\index.html', 'examples',
          (Join-Path $nn 'plans.json'), (Join-Path $nn 'dataset.json'),
          (Join-Path $nn 'fold_0\checkpoint_best.pth'))
$missing = @($need | Where-Object { -not (Test-Path -LiteralPath $_) })
if ($missing.Count) {
    Write-Host '  ⚠ 缺少：' -ForegroundColor Red
    $missing | ForEach-Object { Write-Host "     $_" -ForegroundColor Red }
} else {
    Write-Host '  ✔ 都在'
}

Write-Host '== 完成。這層現在的內容： =='
Get-ChildItem -LiteralPath $root | Sort-Object { -not $_.PSIsContainer }, Name |
    ForEach-Object { Write-Host ('  ' + $(if ($_.PSIsContainer) { $_.Name + '\' } else { $_.Name })) }

# 最後把自己也收進「其他」
Move-To (Split-Path -Leaf $MyInvocation.MyCommand.Path) $other
