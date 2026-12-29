#!/usr/bin/env bash
# install_shortcut.sh - 在桌面建立「根管工作長度估測系統」捷徑（Jetson / Ubuntu）
# 用法（在板子的終端機執行，只需一次）：
#   cd ~/Desktop/gui_v3_nano
#   bash install_shortcut.sh            # 只建立桌面捷徑
#   bash install_shortcut.sh --autostart  # 另外設定登入桌面後自動啟動
#   bash install_shortcut.sh --remove     # 移除捷徑與自動啟動
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
DESKTOP="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
NAME="rootcanal-gui.desktop"
SHORTCUT="$DESKTOP/$NAME"
AUTOSTART="$HOME/.config/autostart/$NAME"

if [ "${1:-}" = "--remove" ]; then
  rm -f "$SHORTCUT" "$AUTOSTART" "$DIR/start_gui.sh"
  echo "已移除捷徑與自動啟動。"
  exit 0
fi

[ -f "$DIR/server.py" ] || { echo "找不到 $DIR/server.py，請把本腳本放在 gui 資料夾內再執行"; exit 1; }

# ---- 啟動腳本：伺服器已在跑就只開瀏覽器，否則啟動 server.py ----
cat > "$DIR/start_gui.sh" <<'EOS'
#!/usr/bin/env bash
cd "$(dirname "$0")"
URL=http://127.0.0.1:7860
if curl -s -o /dev/null --max-time 2 "$URL/api/status"; then
  echo "系統已在執行，直接開啟瀏覽器。"
  xdg-open "$URL" >/dev/null 2>&1 &
  sleep 3
  exit 0
fi
echo "啟動中，載入模型約需數十秒。關閉這個視窗就會停止系統。"
python3 server.py
echo
read -r -p "系統已停止。按 Enter 關閉視窗..." _
EOS
chmod +x "$DIR/start_gui.sh"

# ---- 桌面捷徑 ----
mkdir -p "$DESKTOP"
cat > "$SHORTCUT" <<EOS
[Desktop Entry]
Type=Application
Name=根管工作長度估測系統
Comment=啟動 server.py 並開啟瀏覽器
Exec=bash "$DIR/start_gui.sh"
Path=$DIR
Icon=applications-science
Terminal=true
EOS
chmod +x "$SHORTCUT"
gio set "$SHORTCUT" metadata::trusted true 2>/dev/null || true
echo "已建立桌面捷徑：$SHORTCUT"

if [ "${1:-}" = "--autostart" ]; then
  mkdir -p "$(dirname "$AUTOSTART")"
  cp "$SHORTCUT" "$AUTOSTART"
  echo "已設定登入桌面後自動啟動：$AUTOSTART"
fi
echo "若圖示上有叉號或點了沒反應：在圖示上按右鍵 → Allow Launching（允許啟動）。"
