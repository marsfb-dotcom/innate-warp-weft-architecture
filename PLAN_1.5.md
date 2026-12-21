# IWWA 1.5 第二輪：盤點與計畫

構想與設計：陳彥志 Chen Yen Chih (Taiwan, ROC)｜2026-12-22
授權：文件 CC BY-NC 4.0、程式 PolyForm Noncommercial 1.0.0（商業須授權 marsfb@gmail.com）

本輪目標：修正版本/授權/實驗問題，讓感官自我評估、時間同步、感官內部多維表徵成為可驗證工程能力。不擴張理論、不改預註冊門檻、文件設計不寫成已完成能力。

## 現有程式盤點

| 項目 | 狀態 | 說明 |
|---|---|---|
| prototype/iwwa_encoder.py | 已實作 | 多模態編碼器、信任閘門、來源標示、價值公理、記憶分層；模擬資料、可靠度近先知 |
| prototype/iwwa_prototype.py | 已實作 | 接杯子機制示意（假設常數，非證據） |
| benchmark/iwwa_bench.py | 已實作 | 遮觸覺小基準，5 種子，含嶺迴歸強基線；可靠度由生成器提供 |
| benchmark/examples/ | 已實作 | 自帶模型範本 |
| Sensor Self-Assessment | 本輪新增最小版 | benchmark/sensor_self_assessment.py |
| Temporal Alignment | 本輪新增最小版 | benchmark/temporal_alignment.py |
| 感官內部多維表徵消融 | 僅設計 | ROADMAP P1，未實作 |
| 主動探索 | 僅設計 | ROADMAP P1，未實作 |
| 真實感測器實驗 | 僅規劃 | ROADMAP P1，未實作 |

## P0 文件六項驗證

1. 版本統一：README/SPEC_OVERVIEW/PREREGISTRATION/LICENSE/CHANGELOG 正式版 1.4 一致；SPEC.md 為 1.2 公開歷史版本並已標記。1.5 為開發中，CHANGELOG 明列未發布，文件不冒升版號。
2. 版本對照：CHANGELOG 記錄 1.2/1.3/1.4 與 1.5 開發中項目。
3. CHANGELOG 1.4 實際修改已記錄。
4. SPEC 公開矛盾已解：SPEC.md 標歷史存證、現行概要 SPEC_OVERVIEW、保留版為介面細節/參數/訓練配方/商業條款。
5. prototype 與 benchmark 授權：LICENSE-CODE 明列兩者皆 PolyForm Noncommercial；benchmark/README 另有授權聲明。
6. 預註冊鎖定：tag 與 Zenodo 版本 DOI 未完成，PREREGISTRATION 已如實標示「尚未鎖定」，結果皆探索性。

## 本輪實作與驗收

- Sensor Self-Assessment：推論不給真實可靠度；已知故障（噪聲）訓練、未知故障（遮擋/增益/截斷）測試；對照固定/傳統單特徵/先知。驗收：可重跑、5 種子、量化 MAE/AUROC/下游 MSE、失敗案例與限制寫入 benchmark/REPORT_1.5.md。
- Temporal Alignment：同事件三感官不同延遲＋干擾事件；互相關估延遲、校正後關聯、衝突標記；對照零延遲基準。驗收同上（延遲 MAE、關聯 P/R/F1、衝突攔截率）。
- P1 只寫設計進 ROADMAP，不宣稱實作。
- 生物例子表述精確化寫入 SPEC_OVERVIEW。
