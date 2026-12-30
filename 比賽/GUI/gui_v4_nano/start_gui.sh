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
