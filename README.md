
# AI Dance Video Auto-Framing System

An AI-powered video processing application for automatic person tracking and intelligent video framing.

## 1. Project Overview

針對個人舞蹈影片拍攝需求，開發 AI 自動人物追蹤與智慧取景工具。

透過使用者指定追蹤目標，結合 Computer Vision 技術，自動調整影片裁切位置與範圍，將固定視角拍攝的影片轉換為人物跟隨式的直式影片，降低人工後製成本。

## 2. Motivation

平時有自行拍攝舞蹈影片的習慣，但在缺乏攝影協助的情況下，通常只能透過固定腳架拍攝，再利用後製軟體手動調整影片取景。

傳統方式需要逐一設定關鍵影格，不僅耗費時間，人物移動時也容易產生不自然的鏡頭變化。

因此，希望運用 Computer Vision 技術，開發一套能夠自動追蹤指定人物並動態調整取景範圍的影片處理工具，提升舞蹈影片後製效率。

## 3. Features

### 3.1 Person Detection & Tracking

整合 YOLO11 Pose 與 ByteTrack，取得人物偵測結果、追蹤 ID 及人體姿態關鍵點資訊。

### 3.2 Target Person Selection

透過 OpenCV 提供使用者框選目標人物，並利用 IoU (Intersection over Union) 比對選取區域與偵測框，配對對應追蹤 ID，持續追蹤指定對象。

### 3.3 Tracking Position Prediction

使用 Kalman Filter 預測人物移動位置，結合 Dead Zone 與平滑化控制，減少鏡頭頻繁移動造成的畫面抖動。

### 3.4 Intelligent Auto-Framing

根據人體姿態關鍵點、軀幹比例及移動速度，動態調整影片裁切範圍與 Zoom，兼顧人物完整度與畫面構圖。

### 3.5 Video Processing & Export

使用 OpenCV 進行影格裁切、縮放及影片輸出，並整合 FFmpeg 保留原始影片音訊。

## 4. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Object Detection & Pose Estimation | YOLO11 Pose |
| Object Tracking | ByteTrack |
| Computer Vision | OpenCV |
| Tracking Prediction | Kalman Filter |
| Video Processing | FFmpeg |

## 5. System Workflow

1. **Input Video** - 輸入原始影片。
2. **Person Detection** - 使用 YOLO11 Pose 偵測影片中的人物。
3. **Target Selection** - 使用者框選欲追蹤的人物。
4. **Person Tracking** - 透過 ByteTrack 持續追蹤指定人物。
5. **Position Prediction** - 使用 Kalman Filter 與平滑化機制調整追蹤位置。
6. **Dynamic Framing** - 根據人物位置與姿態動態調整裁切範圍。
7. **Video Export** - 輸出自動取景後的影片，並保留原始音訊。

## 6. Current Progress

目前已完成：

- [x] 影片輸入與讀取
- [x] 使用者選取指定追蹤人物
- [x] 人物偵測與持續追蹤
- [x] 動態裁切與 Zoom 調整
- [x] 影片輸出及原始音訊保留
- [x] 不同舞蹈場景的實際測試

目前系統已具備基本的影片自動追蹤與取景處理流程，仍持續進行功能完善與效能優化。

## 7. Future Roadmap

- [ ] **GUI Development** - 開發圖形化操作介面，整合影片上傳、人物選取及影片輸出流程。
- [ ] **Performance Optimization** - 優化模型推論與影片處理效能，縮短影片輸出時間。
- [ ] **Tracking Stability** - 強化目標遺失後的重新識別與追蹤恢復能力。
- [ ] **Feature Expansion** - 擴充多人場景下的指定人物追蹤能力，提升不同拍攝情境的適用性。
