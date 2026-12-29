#!/usr/bin/env bash
# setup_jetson.sh - Jetson Orin Nano (JetPack 6.2 / L4T R36.4.3 / Python 3.10) 環境安裝
# 用法（在板子的終端機執行）：
#   cd ~/Desktop/gui_v3
#   bash setup_jetson.sh 2>&1 | tee setup_log.txt
# 來源：Ultralytics Jetson 指南的 JetPack 6.1 段落（該指南沒有 6.2 專屬段落）
#       https://docs.ultralytics.com/guides/nvidia-jetson/
set -euo pipefail

WHL=https://github.com/ultralytics/assets/releases/download/v0.0.0
CUDSS_DEB=cudss-local-tegra-repo-ubuntu2204-0.7.1_0.7.1-1_arm64.deb

echo "=== [0/6] 檢查時鐘（時間錯誤會讓 HTTPS 下載失敗）==="
sudo timedatectl set-ntp true || true
date
if [ "$(date +%Y)" -lt 2026 ]; then
  echo "時鐘不對。先執行： sudo date -s \"YYYY-MM-DD HH:MM:SS\"  再重跑本腳本"
  exit 1
fi

echo "=== [1/6] apt 與 pip ==="
sudo apt update
sudo apt install -y python3-pip wget
python3 -m pip install -U pip

echo "=== [2/6] Ultralytics（會順便裝到 CPU 版 torch，下一步覆蓋）==="
python3 -m pip install ultralytics

echo "=== [3/6] 換成 Jetson 用的 PyTorch / Torchvision ==="
python3 -m pip install "$WHL/torch-2.10.0-cp310-cp310-linux_aarch64.whl"
python3 -m pip install "$WHL/torchvision-0.25.0-cp310-cp310-linux_aarch64.whl"

echo "=== [4/6] cuDSS（torch 2.10.0 需要）==="
cd /tmp
wget -c "https://developer.download.nvidia.com/compute/cudss/0.7.1/local_installers/$CUDSS_DEB"
sudo dpkg -i "$CUDSS_DEB"
sudo cp /var/cudss-local-tegra-repo-ubuntu2204-0.7.1/cudss-*-keyring.gpg /usr/share/keyrings/
sudo apt-get update
sudo apt-get -y install cudss
cd - >/dev/null

echo "=== [5/6] onnxruntime-gpu 與 gui_v3 的其他套件 ==="
python3 -m pip install "$WHL/onnxruntime_gpu-1.24.0-cp310-cp310-linux_aarch64.whl"
python3 -m pip install flask scipy pandas openpyxl

echo "=== [6/6] 驗證（請把以下輸出貼回給 Claude）==="
python3 - <<'EOF'
import torch, torchvision, ultralytics, numpy
print("torch       :", torch.__version__)
print("torchvision :", torchvision.__version__)
print("ultralytics :", ultralytics.__version__)
print("numpy       :", numpy.__version__)
print("CUDA 可用   :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU         :", torch.cuda.get_device_name(0))
try:
    import tensorrt
    print("tensorrt    :", tensorrt.__version__)
except Exception as e:
    print("tensorrt    : 匯入失敗 ->", e)
EOF
echo "=== 完成。CUDA 可用 應為 True ==="
