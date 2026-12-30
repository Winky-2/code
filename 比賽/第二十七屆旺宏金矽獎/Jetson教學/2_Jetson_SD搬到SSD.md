# Jetson Orin Nano：把 SD 卡上的系統整份搬到 SSD（指令整理）

適用：JetPack 6.2、系統目前裝在 microSD 卡、板子背面有 M.2 NVMe SSD。
做法：用 JetsonHacks 的 migrate-jetson-to-ssd 腳本，全程在板子上完成，不需要另一台 Ubuntu 電腦。
所有指令都在**板子的終端機**（Ctrl+Alt+T，bash）執行，照順序做。

> ⚠️ 這份流程還沒在你們的板子上實測過。
> 三支腳本的用法來自該專案的 README；標「補充」的步驟是通用的 Linux 做法，不在 README 內。

---

## 0. 動手前確認

- [ ] SSD 上原有的資料會**全部清除**。板子是借來的，先取得所有人同意。
- [ ] SSD 容量要大於 SD 卡（64 GB）。
- [ ] 系統已經設定好、確認可用（PyTorch、nnunetv2、GUI 都跑得起來）。搬的是整份系統，之後不用重裝。
- [ ] 重要檔案先備份到隨身碟（至少 GUI 資料夾裡的 `records/`）。
- [ ] 板子接穩定電源，過程中不要斷電。
- [ ] 板子能上網（步驟 3 要下載腳本）。

---

## 1. 確認板子認得 SSD

```bash
lsblk
findmnt -n -o SOURCE /
```

預期：

- `lsblk` 同時列出 `mmcblk0`（SD 卡）與 `nvme0n1`（SSD）
- `findmnt` 顯示 `/dev/mmcblk0p1`（代表目前從 SD 卡開機）

看不到 `nvme0n1`：關機斷電，檢查 SSD 有沒有插緊、螺絲有沒有鎖好。

比對兩者的磁區大小，兩行印出的數字要相同（通常是 512）：

```bash
sudo blockdev --getss /dev/mmcblk0
sudo blockdev --getss /dev/nvme0n1
```

數字不同就先停下來，README 註明只測過兩者相同的組合。

---

## 2. 清空 SSD（補充；`lsblk` 顯示 nvme0n1 底下已有分割區時才需要）

```bash
sudo umount /dev/nvme0n1p* 2>/dev/null
sudo wipefs -a /dev/nvme0n1
lsblk /dev/nvme0n1
```

> ⚠️ 無法復原。裝置名稱務必是 `nvme0n1`；打成 `mmcblk0` 會清掉正在使用的 SD 卡。

做完後 `lsblk /dev/nvme0n1` 應該只剩 `nvme0n1` 一行，底下沒有分割區。

---

## 3. 下載搬移腳本

```bash
date
sudo apt update
sudo apt install -y git
cd ~
git clone https://github.com/jetsonhacks/migrate-jetson-to-ssd.git
cd migrate-jetson-to-ssd
ls
```

- `date` 顯示的年份不對時先校時，否則下載會出現憑證錯誤：`sudo timedatectl set-ntp true`
- `ls` 應該看到 `make_partitions.sh`、`copy_partitions.sh`、`configure_ssd_boot.sh`

---

## 4. 依序執行三支腳本

**一支跑完、沒有錯誤訊息，再跑下一支。出錯就停下來，不要往下做。**

```bash
sudo bash make_partitions.sh
```

在 SSD 上建立與 SD 卡相同的分割區配置。

```bash
sudo bash copy_partitions.sh
```

把 SD 卡各分割區的資料複製到 SSD。SD 卡已用約 21 GB 以上，要等一段時間，期間不要斷電。

```bash
sudo bash configure_ssd_boot.sh
```

把開機設定（`/boot/extlinux/extlinux.conf`、`/etc/fstab`）改成指向 SSD。

腳本預設 SD 卡是 `/dev/mmcblk0`、SSD 是 `/dev/nvme0n1`。裝置名稱不同時先看說明：

```bash
sudo bash make_partitions.sh -h
```

---

## 5. 改從 SSD 開機並驗證

README 只寫「重新開機驗證，必要時到 UEFI 調整開機順序」。
這裡用較保守的做法（補充）：關機後拔掉 SD 卡再開機，板子上只剩 SSD 可以開機，結果最明確。

```bash
sudo poweroff
```

1. 等板子完全關機，拔掉 DC 電源
2. 取出 SD 卡（收好，當備份）
3. 接回電源開機

開機後檢查：

```bash
findmnt -n -o SOURCE /
df -h /
date
```

- `findmnt` 顯示 `/dev/nvme0n1p1` → 已經從 SSD 開機
- `date` 時間不對 → `sudo timedatectl set-ntp true`

**開不了機時**：關機、插回 SD 卡再開機，就會回到原本的系統。

**想留著 SD 卡不拔、卻仍從 SD 卡開機時**：開機時按 Esc 進入 UEFI 選單 →
Boot Maintenance Manager → Boot Options → Change Boot Order → 把 NVMe 裝置移到最上面 → 儲存後重開機。
（選單名稱可能因韌體版本略有不同，尚未在你們的板子上確認。）

---

## 6. 把根分割區擴大到整顆 SSD（補充）

複製過去的根分割區大小可能仍與 SD 卡相同（約 57 GB）。先看現況：

```bash
lsblk /dev/nvme0n1
df -h /
```

`df` 顯示的容量已接近 SSD 全容量就不用做。否則在**已從 SSD 開機**的狀態下執行：

```bash
sudo apt install -y cloud-guest-utils
sudo growpart /dev/nvme0n1 1
sudo resize2fs /dev/nvme0n1p1
df -h /
```

`growpart` 回報 `NOCHANGE` 或無法擴充時，代表根分割區後面沒有緊鄰的可用空間。
不要硬改，先把下面兩行的輸出留下來再判斷：

```bash
lsblk /dev/nvme0n1
sudo parted /dev/nvme0n1 print
```

---

## 7. 搬完後確認系統

帳號、已安裝的套件、資料夾路徑都和搬移前相同。到 GUI 資料夾確認：

```bash
python3 -c "import torch; print('CUDA:', torch.cuda.is_available())"
python3 server.py
```

`CUDA: True` 且介面右上角顯示 GPU 名稱就沒問題。

---

## 8. 歸還板子前：只清掉自己的資料

系統、VS Code、Chromium、中文輸入法、PyTorch 等套件都留在 SSD 上，只移除你們自己的東西。
在**從 SSD 開機**的狀態下做（`findmnt -n -o SOURCE /` 顯示 `/dev/nvme0n1p1`）。

### 8-1. 把要留的東西帶走

### 8-2. 移除桌面捷徑與 GUI 資料夾、清掉下載、垃圾桶與搬移腳本

`/Downloads` 裡如果有**板子主人的檔案**或**有關環境的檔案**，就改成只刪自己的。

### 8-3. 瀏覽器：移除登入的帳號與瀏覽紀錄

若只有登入CACV的帳號就不用登出

### 8-4. 移除存在板子上的 Wi-Fi 帳號密碼

校園 Wi-Fi 是用你自己的學校帳號登入的，一定要刪。先列出，再刪掉自己加的：

```bash
nmcli connection show
sudo nmcli connection delete "nuu-802.1x"
```

連過手機熱點的話，用同一個指令把熱點名稱也刪掉。刪完板子會斷網，所以這步放後面做。

### 8-5. VS Code

如果登入過 GitHub 或 Microsoft 帳號：開啟 VS Code → 左下角人像圖示 → Sign Out。

### 8-6. 讓 SSD 真正釋放已刪除的區塊

```bash
sudo fstrim -av
```

`rm` 只是移除檔案索引；`fstrim` 會通知 SSD 回收這些區塊，被刪的檔案就很難再救回來。這不是保證無法復原的安全抹除。

### 8-7. 交還

- 登入帳號與密碼還是你們設的那組，交還時要告訴板子主人，或先改成講好的密碼：`passwd`
- 關機：`sudo poweroff`

留在板子上的：Ubuntu 系統、VS Code、Chromium、中文輸入法、PyTorch／Ultralytics／nnunetv2 等 Python 套件。

---

## 常見狀況

| 現象                                       | 原因                             | 處理                                     |
| ------------------------------------------ | -------------------------------- | ---------------------------------------- |
| `lsblk` 看不到 `nvme0n1`               | SSD 沒插好，或板子不支援這顆 SSD | 關機斷電後重插；仍看不到就換一顆測試     |
| `git clone` 憑證錯誤                     | 板子時鐘不對                     | `sudo timedatectl set-ntp true` 後重試 |
| 搬完後 `findmnt` 仍是 `/dev/mmcblk0p1` | UEFI 仍優先從 SD 卡開機          | 關機拔掉 SD 卡，或到 UEFI 調整開機順序   |
| 搬完後 `df -h /` 容量仍與 SD 卡相同      | 根分割區大小沿用 SD 卡           | 做步驟 6                                 |
| 拔掉 SD 卡後開不了機                       | SSD 的開機設定沒寫好             | 插回 SD 卡開機，從步驟 2 重做            |

## 風險

- NVIDIA 論壇有使用者回報嘗試搬到 NVMe 之後，連原本的 SD 卡都無法開機。
- README 提到部分失敗案例的共同點是 32 GB 的 SD 卡（你們是 64 GB）。
- 最壞情況：重燒 SD 卡；仍無法開機就需要另一台 Ubuntu 電腦用 SDK Manager 重刷。

## 來源

- JetsonHacks migrate-jetson-to-ssd：https://github.com/jetsonhacks/migrate-jetson-to-ssd
- NVIDIA 論壇，搬移後無法開機的案例：https://forums.developer.nvidia.com/t/jetson-orin-nano-stuck-in-boot-recovery-loop-after-nvme-migration-attempt/369213
