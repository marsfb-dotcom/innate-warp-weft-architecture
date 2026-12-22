# IWWA 1.5 第三輪 P0-4：FiLM 特徵層閘門結果核實
# 構想與設計：陳彥志 Chen Yen Chih (Taiwan, ROC)｜2026-12-22
# 授權：PolyForm Noncommercial License 1.0.0（非商業免費，商業須授權 marsfb@gmail.com）
# Required Notice: Copyright (c) 2026 Chen Yen Chih (Taiwan, ROC) (陳彥志).
#
# 核實項目（不重跑訓練、不改場景、不改門檻）：
# 1. 由 ../dynamic_scene/film_gate/film_gate_results.json 的逐種子 runs
#    重算 summary（mean/std）與配對差 95% CI（含 AUROC/突發 AUROC/MSE/
#    突發 MSE/ECE），與檔案內 summary/paired 對照，差異須在四捨五入內。
# 2. 種子分離：調參種子 0-2、測試種子 100-109，無重疊（讀程式碼常數核對）。
# 3. 調參預算：4 組候選架構，選中組與 tune_summary 一致（AUROC 最高、
#    MSE 次之的選擇規則重算）。
# 4. 對照完整性：特徵層（FiLM）/輸出層（逐維度學習閘門、舊手工閘門）/
#    聯合 MLP/嶺迴歸/消融（無情境、僅可靠度）皆在同一 runs 內配對。
# 誠實聲明：本腳本核實的是「報告數字與逐種子原始結果一致」，
#           不等於獨立重跑訓練；模擬資料天花板仍在。
# 重現：python3 verify_film_gate.py
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FILM_DIR = os.path.join(HERE, "..", "dynamic_scene", "film_gate")
METRICS = ["auroc", "auroc_burst", "mse", "mse_burst", "mse_calm", "ece"]
METHODS = ["ridge_rel", "joint_mlp", "learned_gate_perdim",
           "iwwa_encoder_trust_gate", "film_gate", "film_no_context",
           "film_rel_only"]


def paired_ci(diffs):
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    mean = float(d.mean())
    # t 臨界值（df=n-1），n=10 時 2.262；與 dynamic_scene.paired_ci 同法
    tcrit = {4: 2.776, 5: 2.571, 9: 2.262}.get(n - 1, 1.96)
    half = tcrit * float(d.std(ddof=1)) / np.sqrt(n) if n > 1 else 0.0
    return {"mean": round(mean, 4), "ci95": [round(mean - half, 4),
                                             round(mean + half, 4)],
            "wins": int((d > 0).sum()), "n": n}


def main():
    res = json.load(open(os.path.join(FILM_DIR, "film_gate_results.json"),
                         encoding="utf-8"))
    runs = res["runs"]
    checks = []

    # 1. summary 重算
    max_err = 0.0
    recomputed = {}
    for m in METHODS:
        recomputed[m] = {}
        for k in METRICS:
            vals = [r[m][k] for r in runs]
            mean, std = float(np.mean(vals)), float(np.std(vals))
            recomputed[m][k] = {"mean": round(mean, 4), "std": round(std, 4)}
            file_v = res["summary"][m][k]
            max_err = max(max_err, abs(file_v["mean"] - mean),
                          abs(file_v["std"] - std))
    checks.append({"check": "summary 重算與檔案一致（容差 5e-5）",
                   "max_abs_err": max_err, "pass": bool(max_err <= 5.1e-5)})

    # 2. 配對差重算（含 ECE，報告原表未列，本輪補）
    pairs = {}
    for other in METHODS:
        if other == "film_gate":
            continue
        pairs[f"film_gate_minus_{other}"] = {
            k: paired_ci([r["film_gate"][k] - r[other][k] for r in runs])
            for k in METRICS}
    # 與檔案內 paired（auroc/auroc_burst）對照
    pair_err = 0.0
    for other in ["joint_mlp", "learned_gate_perdim",
                  "iwwa_encoder_trust_gate", "film_no_context",
                  "film_rel_only"]:
        for k in ["auroc", "auroc_burst"]:
            file_p = res["paired"][f"film_gate_minus_{other}_{k}"]
            mine = pairs[f"film_gate_minus_{other}"][k]
            pair_err = max(pair_err, abs(file_p["mean"] - mine["mean"]))
    checks.append({"check": "配對差重算與檔案一致（容差 5e-5）",
                   "max_abs_err": pair_err, "pass": bool(pair_err <= 5.1e-5)})

    # 3. 種子分離與調參預算（讀程式碼）
    src = open(os.path.join(FILM_DIR, "film_gate.py"), encoding="utf-8").read()
    tune_seeds = [0, 1, 2] if "for seed in [0, 1, 2]" in src else None
    test_seeds = res["test_seeds"]
    checks.append({"check": "調參/測試種子無重疊",
                   "tune_seeds": tune_seeds, "test_seeds": test_seeds,
                   "pass": bool(tune_seeds and
                                not set(tune_seeds) & set(test_seeds))})
    n_configs = len(re.findall(r'"[A-D]_[A-Za-z0-9_]+":\s+dict\(', src))
    tune = res["tune_summary"]
    best = max(tune, key=lambda n: (tune[n]["auroc"], -tune[n]["mse"]))
    checks.append({"check": "調參候選數與選中組重算一致",
                   "n_configs": n_configs, "chosen": res["chosen_config"],
                   "recomputed_best": best,
                   "pass": bool(n_configs == 4 and
                                best == res["chosen_config"])})

    # 4. 對照完整性
    present = all(m in runs[0] for m in METHODS)
    checks.append({"check": "特徵層/輸出層/MLP/嶺迴歸/消融同 runs 配對",
                   "methods": METHODS, "pass": bool(present)})

    out = {"checks": checks, "recomputed_summary": recomputed,
           "film_gate_paired_diffs": pairs,
           "all_pass": all(c["pass"] for c in checks)}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    json.dump(out, open(os.path.join(HERE, "verify_film_gate_results.json"),
                        "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
