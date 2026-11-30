# AI Dance Video Auto-Framing System

以 Python、YOLO11 Pose 與 ByteTrack 製作的舞蹈影片自動取景工具。使用者在影片第一個畫面框選人物，程式追蹤目標並輸出直式影片，適合固定機位拍攝、需要人物跟隨取景的情境。

## Demo

以下為原始畫面與 AI 自動取景結果的並排比較：

![原始影片與 AI 自動取景結果比較](comparison_TOESA_demo.gif)

## 功能

- 使用 YOLO11 Pose 偵測人物與姿態關鍵點，並以 ByteTrack 維持影格間的追蹤 ID。
- 以 OpenCV 框選目標人物，並透過 IoU 將選取區域配對到追蹤結果。
- 以 Kalman Filter 預測人物位置，搭配 Dead Zone 與平滑控制減少鏡頭抖動。
- 依軀幹比例與移動速度調整裁切範圍，將影片轉為直式構圖。
- 使用 FFmpeg 將原影片音訊合併至輸出影片。
- 可在預覽視窗按 `R` 重新選擇追蹤目標，按 `Esc` 中止處理。

## 技術

| 項目 | 使用技術 |
|---|---|
| 語言 | Python 3.10+ |
| 人物偵測與人體姿態估測 | Ultralytics YOLO11 Pose |
| 追蹤 | ByteTrack（Ultralytics tracker）|
| 影像與影片處理 | OpenCV、NumPy |
| 位置預測 | OpenCV Kalman Filter |
| 音訊合併 | FFmpeg |
| 可選模型匯出 | Ultralytics Export、OpenVINO 或 ONNX |

## 環境需求

- Python 3.10 或更新版本。
- FFmpeg，且 `ffmpeg` 指令需能從終端機找到。程式需要它將原始音訊合併至輸出影片。
- CPU 可執行推論；若安裝了相容的 PyTorch CUDA 環境，程式會自動使用 CUDA。
- 首次載入預設模型時，Ultralytics 可能會下載 `yolo11n-pose.pt`，需要網路連線。也可以自行下載模型並用 `--model` 指定路徑。

## 安裝

在專案資料夾建立並啟用虛擬環境：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

若 PowerShell 不允許啟用腳本，可直接使用虛擬環境中的 Python 執行命令，例如：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

請依照 PyTorch 官方安裝方式選擇適合電腦的 CPU 或 CUDA 版本。`requirements.txt` 中的 `torch` 是一般安裝設定；CUDA 環境可能需要以官方提供的指令安裝對應版本。

## 使用方式

指定輸入影片：

```powershell
python YOLO_track.py --input "D:\videos\dance.mp4"
```

預設輸出為輸入影片旁的 `dance - Output.mp4`。也可以指定輸出位置、模型與輸出尺寸：

```powershell
python YOLO_track.py --input "D:\videos\dance.mp4" --output "D:\videos\dance-vertical.mp4" --model yolo11n-pose.pt --width 1080 --height 1920
```

如果省略 `--input`，程式會提示輸入影片檔名；相對路徑以程式所在資料夾為基準。執行後在第一個影片畫面拖曳框選目標，再按 Enter 或 Space 確認。處理期間，預覽視窗按 `R` 可重新選人，按 `Esc` 可停止。

常用參數：

| 參數 | 預設值 | 說明 |
|---|---:|---|
| `--input` | 提示輸入 | 來源影片路徑 |
| `--output` | 輸入檔名加 ` - Output.mp4` | 輸出影片路徑 |
| `--model` | `yolo11n-pose.pt` | YOLO Pose 權重檔或 Ultralytics 模型名稱 |
| `--width` / `--height` | `1080` / `1920` | 輸出影片尺寸 |
| `--no-preview` | 關閉時為否 | 不顯示處理預覽視窗 |
| `--torso-scale` | `2.55` | 裁切高度相對軀幹長度的比例；較大通常會顯示更多畫面 |
| `--headroom` | `0.20` | 頭部上方留白比例 |
| `--max-missed-frames` | `90` | 目標暫時消失時，最多沿用前一取景的影格數 |

完整參數可用 `python YOLO_track.py --help` 查看。

## 匯出模型（選用）

`export_model.py` 以與追蹤程式相同的 `yolo11n-pose.pt` 為預設模型，預設匯出 OpenVINO 格式：

```powershell
python export_model.py
```

也可指定模型、格式或匯出尺寸：

```powershell
python export_model.py --model yolo11m-pose.pt --format onnx --imgsz 640
```

匯出功能由 Ultralytics 提供；格式所需的額外套件會依其環境要求安裝。模型匯出是額外工具，`YOLO_track.py` 目前預設直接載入 `.pt` Pose 權重，並不會自動改用匯出的 OpenVINO 或 ONNX 模型。

## 處理流程

1. 讀取影片並取得影格率。
2. 在第一個畫面框選目標人物。
3. 偵測人物、配對追蹤 ID，並估算位置與姿態。
4. 平滑追蹤位置和裁切範圍，產生直式畫面。
5. 輸出影片，並以 FFmpeg 合併來源影片音訊。

## 專案結構

```text
YOLO_tracker/
├── .gitignore          # 排除影片、模型權重與暫存檔
├── YOLO_track.py       # 追蹤、動態取景與影片輸出
├── export_model.py     # YOLO Pose 模型匯出工具
├── comparison_TOESA_demo.gif # 原始影片與 AI 自動取景結果比較
├── requirements.txt    # Python 套件需求
└── README.md           # 專案與操作說明
```

影片、模型權重與產生的模型目錄不會納入 Git。請自行準備輸入影片與模型；處理輸出預設寫在來源影片旁。

## 已完成與限制

目前包含影片讀取、互動式選人、人物追蹤、動態裁切、預覽、重新選擇目標、影片輸出與音訊合併，並以不同舞蹈場景進行實際測試。追蹤品質仍會受遮擋、光線、人物尺寸、快速移動及背景複雜度影響；目標短暫消失時會沿用上一個取景，重新接回目標則依最近位置估算，並非外觀辨識式重新識別。

後續可改善：

- 建立圖形化介面，整合影片選取、人物框選和輸出設定。
- 評估模型推論與影片處理速度，加入可重現的效能數據。
- 改善長時間遮擋後的目標重新識別與追蹤恢復。
- 整理追蹤、取景與影片輸出模組，並補上自動化測試。
