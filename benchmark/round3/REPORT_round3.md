# IWWA 1.5 第三輪技術審查與升級報告

構想與設計：陳彥志 Chen Yen Chih (Taiwan, ROC)｜2026-12-22
授權：文件 CC BY-NC 4.0、程式 PolyForm Noncommercial 1.0.0（商業須授權 marsfb@gmail.com）

原則：不擴張理論、不調場景刷數字、不把設計寫成已完成能力、數字照實（輸了照寫）。
本輪除真實資料場外皆為模擬資料，結果探索性；預註冊尚未鎖定，不得宣稱預註冊實驗。

## P0-1 版本一致性核對（2026-12-22 實查 GitHub）

| 項目 | 現況 |
|---|---|
| README | 修訂 1.4（正式版）；本輪補版本狀態說明 |
| 1.5 | 開發中、未發布（CHANGELOG 標示） |
| SPEC.md | 修訂 1.2 完整規格，公開歷史存證 |
| SPEC_OVERVIEW / PREREGISTRATION | 修訂 1.4 |
| LICENSE | 文件 CC BY-NC 4.0、程式 PolyForm Noncommercial 1.0.0（benchmark/ 含 round3/） |
| Git tag | v1.0.0、v1.2.0、v1.3.0；**無 prereg-v1.4** |
| Release | 最新 v1.3.0；1.4、1.5 未發 Release |
| Zenodo DOI | 10.5281/zenodo.25505467（修訂 1.0 存檔，非預註冊鎖定；本輪查證時 DOI 解析回 403，未能即時複驗，以既有存檔紀錄為準） |

結論：**預註冊尚未鎖定**，文件已如實標示；鎖定（tag＋獨立版本 DOI）前所有結果為探索性。

## P0-2 可靠度自估升級（reliability_round3.py，10 種子）

五場景：多感官同時失效、相關故障、合理不一致、未知故障（含 drift/swap）、無乾淨參照；
訓練只用 clean+noise。對照固定 0.7／嶺迴歸（僅品質）／一致性（僅殘差）／MLP／IWWA
（品質＋一致性＋分箱校準＋異質不確定性區間）＋兩消融。詳見 REPORT_reliability_round3.md。

- IWWA 完整版不是全場景贏家：噪聲型退化（相關故障 MAE 0.088、無乾淨參照 0.089）
  贏固定/嶺迴歸/一致性，與 MLP 打平微輸；多重失效（0.201）與未知故障（0.186）
  輸純一致性版（0.134、0.149），配對差 CI 全在正側。
- 消融定位：品質特徵在多重失效/未知故障是負資產（只學過噪聲長相，稀釋殘差警訊），
  去品質版該兩場景全場最佳；一致性殘差是承重牆，去一致性五場景全變差。
- 合理不一致誤報率 2.5%，但下游 MSE 反比固定權重差——單幀下「環境真變 vs 故障」
  不可辨識。
- 校準分布外失效：90% 覆蓋率在多重失效/未知故障崩到 0.65，ECE 0.13–0.15；
  一致性版寬區間維持 0.93–0.95。
- 未解問題：「特徵來源可信度閘門」為下一輪假設，未宣稱有效。

## P0-3 時間同步升級（temporal_round3.py，10 種子×8 場景）

替代錨點、時鐘漂移、事件形狀、多事件重疊、延遲變化、錯誤修正、unresolved 保留。
詳見 REPORT_temporal_round3.md。

- IWWA F1 0.876±0.009，對舊版（固定視覺錨點貪婪 0.770）Δ+0.106 [0.094, 0.119]，
  對替代錨點貪婪與全域 DP（皆 0.860）約 +0.016（CI 不跨 0）；增益主要來自錨點
  選擇＋延遲模型重估，全域指派增益未兌現。
- 錯誤匹配率 0.085、錯誤衝突率 0.094、延遲 MAE 1.052 步，皆優於對照；
  干擾攔截率 0.747 低於舊版 0.769（舊版以大量真峰 unresolved 換取，須與 recall 並看）。
- 消融：去漂移、去錯誤修正整體各只差 ΔF1 +0.001；漂移估計只在漂移場景兌現
  （延遲 MAE 0.60 對 1.03 步）。
- 失敗點：綜合場景 F1 僅 0.674、延遲 MAE 3.33 步，個別串流 F1=0（初配污染）。

## P0-4 FiLM 核實（verify_film_gate.py）

逐種子重算 summary 與配對差 CI（含原報告未列的 ECE）：與檔案數字一致
（最大誤差 5e-5，四捨五入內）；調參種子 0–2／測試 100–109 無重疊；
調參預算 4 組、選中組重算一致；特徵層/輸出層/MLP/嶺迴歸/消融同 runs 配對。
舊場景（加難靜態）與新場景（動態）分開報告，未混算。

- FiLM AUROC 0.7807、突發 0.7710、MSE 0.0218、突發 MSE 0.0254、ECE 0.0151，
  五項皆為對照中最佳；對嶺迴歸 ECE 差 −0.0020 [−0.0036, −0.0003]。
- 核實範圍：報告數字與逐種子原始結果一致；非獨立重跑訓練。模擬天花板仍在。

## P1-5 多維表徵消融（representation_active_round3.py，7 種子）

等維度預算（每感官 12 維）＋PCA 等維對照。詳見 REPORT_representation_active_round3.md。

- 多維表徵觸覺 MSE 乾淨 0.0140、故障子集 0.0657，大幅贏單一標籤（0.0501/0.1610）
  與平均壓縮（0.0451/0.1962）；去時間 +38%、去殘差故障子集 +8%。
- **輸給等維度 PCA 且輸很多**（PCA 0.0067/0.0209）：模擬訊號近線性，手工結構
  統計量丟資訊。本輪只支持「多維結構 ≫ 單一標籤/平均壓縮」，不支持
  「手工多維 ≫ 資料驅動等維壓縮」。

## P1-6 主動探索與補償邊界（行為層模擬）

- IWWA 邊界版推論升級率 0（含壓力灌水情境；對照三版皆 1.0）、未知承認正確率
  99.8%、已答準確率 85.9%、成本為永遠觀測版 23%。
- 代價：回答率 61%、全體準確率 52.4%（永遠觀測 81.2%）——換「說出口的可信」。
- 限制：升級率 0 由規則構造保證，是規格驗證非能力證明；語言型壓力未測。

## P1-7 真實感測器規劃

寫入 ROADMAP（攝影機/麥克風/IMU 優先，同步、授權、失敗案例預先定義），
僅規劃，未宣稱實作。

## 真實公開資料集驗證（real_data/，RAVDESS）

來源：RAVDESS，Zenodo DOI 10.5281/zenodo.1188976，CC BY-NC-SA 4.0
（Livingstone & Russo 2018）；子集 96 支 full-AV（演員 01–12），原始資料不進倉庫。
高/低喚起二分類，依演員切分 train 64 / test 32，退化人工注入、可靠度自估、5 種子。
詳見 real_data/REPORT_real_data.md。

退化子集 AUROC：僅音訊 0.912、僅影像 0.582、嶺迴歸 0.806、聯合 MLP 0.819、
IWWA FiLM 0.836、FiLM 無情境 0.832。

- **融合輸了**：FiLM 為融合方法中最佳（贏嶺迴歸 +0.030、MLP +0.017，CI 皆含 0；
  情境增益近零 +0.005），但所有融合輸僅音訊（FiLM 差 −0.076，CI 不含 0）。
- 診斷：影像像素統計太弱（0.582 近隨機）混入噪聲；音訊退化沒打傷 MFCC 統計，
  「音訊壞靠影像補」場景未成立；可靠度自估高相關是人工退化副作用，非能力證據；
  test 僅 32 支 CI 寬。下一場需更強影像特徵與更傷特徵的音訊退化。

## 程式碼變更清單（本輪新增，皆在 benchmark/round3/）

- reliability_round3.py / _results.json / REPORT_reliability_round3.md
- temporal_round3.py / _results.json / REPORT_temporal_round3.md
- representation_active_round3.py / _results.json / REPORT_representation_active_round3.md
- verify_film_gate.py / verify_film_gate_results.json
- real_data/real_data_experiment.py / results.json / REPORT_real_data.md
- REPORT_round3.md（本檔）
- 文件：README 版本狀態、CHANGELOG、ROADMAP、PREREGISTRATION 狀態更新

## 可重現執行方式

```bash
cd benchmark/round3
python3 reliability_round3.py            # 約 34 秒
python3 temporal_round3.py               # 約 16 秒
python3 representation_active_round3.py  # 約 6 秒
python3 verify_film_gate.py              # 秒級，讀 ../dynamic_scene 結果
cd real_data && python3 real_data_experiment.py  # 首次自動下載 RAVDESS 子集至快取
```

皆 numpy only（real_data 另需 ffmpeg 抽幀與網路下載資料集）。
