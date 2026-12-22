# IWWA 1.5 第三輪修復 v2：可靠度自估三方向（來源可信度閘門／狀態濾波／校準修復）
# 構想與設計：陳彥志 Chen Yen Chih (Taiwan, ROC)｜2026-12-22
# 授權：PolyForm Noncommercial License 1.0.0（非商業免費，商業須授權 marsfb@gmail.com）
# Required Notice: Copyright (c) 2026 Chen Yen Chih (Taiwan, ROC) (陳彥志).
#
# 背景：第三輪 IWWA（品質+一致性嶺迴歸+分箱校準+異質區間）在 multi_fail/unknown_fault
# 輸純一致性版，去品質版最佳；噪聲場景品質有幫助；90% 覆蓋率在 multi/unknown 崩到 0.65。
# 診斷：品質特徵只學噪聲長相，非噪聲故障看起來健康，稀釋一致性警訊；
#       env 乾淨時一致性版誤傷 env，品質能辯護。
#
# 修復設計 v2（規則先驗定案；尺度參數只用訓練/驗證 clean+noise 定，
#              不用五個測試場景調參；常數為先驗值，寫死於下方並註明）：
# 1) 來源可信度閘門：品質專家 q（=第三輪 iwwa_no_consistency，嶺迴歸+分箱校準）與
#    一致性專家 c（= iwwa_no_quality）各自校準後融合 point = w_c*c + (1-w_c)*q。
#    分歧 d = q - c；其他感官異常度 A = mean_{o!=m}(1 - q_o)（以品質專家看其他感官：
#    品質看得見的污染才需要辯護；品質看不見的未知故障，A 低、信一致性）。
#    衝突因子 cf：僅當一專家說健康（max>0.65）且另一說故障（min<0.60）時強力調權，
#    兩專家同側時近乎平均（保留噪聲場景融合降方差的好處）。
#    logit(w_c) = cf * ALPHA * d / sigma_d - BETA * (A - A0)
#    sigma_d、A0 由驗證集（clean+noise）定尺度；ALPHA=1.5、BETA=2.0 為先驗常數。
#    語意：d>0（品質說健康、一致性警訊）且其他感官乾淨（A 低）=> 信一致性（未知故障）；
#          其他感官異常（A 高，殘差可能被污染）=> 降低 w_c，信品質辯護；
#          d<0（品質警訊、一致性平靜，噪聲簽名）=> 信品質，A 高再加強。
# 2) 狀態濾波（串流版，另行報告、不與 iid 混算）：同五場景故障型態，故障以 80 步區塊
#    持續（區塊內嚴重度固定）、乾淨潛變量隨機漫步緩慢漂移。v2 點估計做 EWMA
#    （alpha=0.25 先驗）＋跳變重置（|新估計-濾波值|>0.35 先驗則直接重置，區塊切換不拖尾）。
# 3) 校準修復：區間半寬 = 第三輪異質區間半寬（k*sig，驗證集定）
#    + 0.25 * 4*w_c*(1-w_c) * |d|        （閘門猶豫時主動承認不確定）
#    + 0.5 * max(0, |d| - d_q90_val)     （分歧超出驗證分布＝OOD，加寬；d_q90 由驗證集定）
#    係數 0.25/0.5 為先驗常數。另設 v2_shrink 消融：分歧超限時點估計向 0.5 收縮
#    point += 0.5 * max(0,|d|-d_q90) * (0.5-point)，驗證收縮有無幫助。
# 消融：v2_no_gate（w_c 固定 0.5，其餘相同）、v2_no_widen（閘門保留、區間不加寬）、
#       串流去濾波即 v2 本身。對照沿用第三輪全部方法＋先知，10 種子、同場景、同資料流
#       （iid 部分 rng 呼叫順序與第三輪相同，逐種子配對可比）。
# 誠實聲明：模擬資料、探索性；監督式訓練；數字照實，輸了照寫，不推 GitHub。
# 重現：python3 reliability_repair.py（numpy only；import 上層 reliability_round3.py 為基底）
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import reliability_round3 as R3

MODS, SCENARIOS = R3.MODS, R3.SCENARIOS
CONTROLS = R3.METHODS  # fixed/ridge/consistency/mlp/iwwa/iwwa_no_consistency/iwwa_no_quality
IID_METHODS = CONTROLS + ["v2", "v2_no_gate", "v2_no_widen", "v2_shrink", "oracle"]
STREAM_METHODS = CONTROLS + ["v2", "v2_filtered", "oracle"]

# 先驗常數（跑測試場景前定案，不依測試結果調整）
ALPHA_GATE = 1.5      # 分歧調權強度（以驗證集 sigma_d 為單位）
BETA_A = 2.0          # 其他感官異常度的辯護強度
WIDEN_GATE_UNC = 0.25  # 閘門猶豫加寬係數
WIDEN_OOD = 0.5       # 分歧超限（OOD）加寬係數
SHRINK_COEF = 0.5     # v2_shrink 收縮係數
EWMA_ALPHA = 0.25     # 串流濾波係數
JUMP_THRESH = 0.35    # 跳變重置門檻
BLOCK_LEN = 80        # 串流故障區塊長度（步）


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class V2:
    """閘門融合估計器。尺度（sigma_d, d_q90, A0）只用驗證集 clean+noise 定。"""

    def __init__(self, assessors, fault_val):
        self.a = assessors
        q, c, A = self._experts(fault_val)
        d = np.concatenate([q[m] - c[m] for m in MODS])
        self.sigma_d = float(max(d.std(), 0.05))
        self.d_q90 = float(np.quantile(np.abs(d), 0.90))
        self.A0 = float(np.mean(np.concatenate([A[m] for m in MODS])))

    def _experts(self, data):
        q, _, _ = self.a.estimate(data, "iwwa_no_consistency")  # 品質專家（已校準）
        c, _, _ = self.a.estimate(data, "iwwa_no_quality")      # 一致性專家（已校準）
        A = {m: np.mean([1 - q[o] for o in MODS if o != m], axis=0) for m in MODS}
        return q, c, A

    def estimate(self, data, variant="v2"):
        q, c, A = self._experts(data)
        est, lo, hi, diag = {}, {}, {}, {}
        for m in MODS:
            d = q[m] - c[m]
            mx, mn = np.maximum(q[m], c[m]), np.minimum(q[m], c[m])
            cf = sigmoid((mx - 0.65) / 0.05) * sigmoid((0.60 - mn) / 0.05)
            if variant == "v2_no_gate":
                w = np.full(len(d), 0.5)
            else:
                logit = cf * ALPHA_GATE * d / self.sigma_d - BETA_A * (A[m] - self.A0)
                w = sigmoid(logit)
            point = w * c[m] + (1 - w) * q[m]
            excess = np.maximum(0, np.abs(d) - self.d_q90)
            if variant == "v2_shrink":
                point = point + SHRINK_COEF * excess * (0.5 - point)
            point = np.clip(point, .05, 1)
            # 基礎異質區間：沿用第三輪 iwwa 的 Wsig/k（驗證集定）
            e = self.a.models[("iwwa", m)]
            f = self.a.fx.features(data, m)
            sig = np.clip(R3.ridge_pred(e["Wsig"], R3.pick(f, e["feat_kind"]))[:, 0], 0, None) + .02
            half = e["k"] * sig
            if variant != "v2_no_widen":
                half = half + WIDEN_GATE_UNC * 4 * w * (1 - w) * np.abs(d) + WIDEN_OOD * excess
            est[m] = point
            lo[m] = np.clip(point - half, 0, 1)
            hi[m] = np.clip(point + half, 0, 1)
            diag[m] = {"w_c": w, "d": d, "A": A[m], "q": q[m], "c": c[m], "cf": cf,
                       "half": half}
        return est, lo, hi, diag


def ewma_filter(est, diag):
    """逐感官 EWMA＋跳變重置；區間以未裁切半寬重建於濾波中心（避免 [0,1] 裁切
    造成的平移不對稱：原區間上界被裁到 1 時，向下平移會假性失去覆蓋）。"""
    est_f, lo_f, hi_f = {}, {}, {}
    for m in MODS:
        x = est[m]
        filt = np.empty_like(x)
        cur = x[0]
        for t in range(len(x)):
            if abs(x[t] - cur) > JUMP_THRESH:
                cur = x[t]
            else:
                cur = EWMA_ALPHA * x[t] + (1 - EWMA_ALPHA) * cur
            filt[t] = cur
        half = diag[m]["half"]
        est_f[m] = np.clip(filt, .05, 1)
        lo_f[m] = np.clip(filt - half, 0, 1)
        hi_f[m] = np.clip(filt + half, 0, 1)
    return est_f, lo_f, hi_f


# ---------- 串流版資料（故障區塊持續、潛變量緩慢漂移） ----------
def clean_from_latent(L, rng):
    n = len(L)
    soft, rough, dens, dtemp, size, moist = [L[:, i] for i in range(6)]
    def nz(s): return rng.normal(0, s, n)
    return {
        "vision": np.column_stack([soft*.8+nz(.08), rough*.9+nz(.08), (1-dens)*.6+nz(.1),
            size+nz(.05), moist*.7+nz(.09), soft*rough+nz(.1), np.sin(rough*3)+nz(.1),
            dens*size+nz(.1), (1-soft)*.8+nz(.08), moist*size+nz(.1), rough**2+nz(.08), soft**2+nz(.08)]),
        "tactile": np.column_stack([soft+nz(.05), rough+nz(.05), dens*.8+nz(.06), dtemp+nz(.05),
            moist*.9+nz(.06), soft*moist+nz(.07), rough*soft+nz(.07), size*.7+nz(.06),
            (1-soft)*dens+nz(.07), np.cos(rough*2)+nz(.08)]),
        "audio": np.column_stack([dens*1.2-size*.5+nz(.07), (1-soft)*.9+nz(.07), dens*soft+nz(.08),
            size+nz(.06), rough*.5+nz(.08), moist*.4+nz(.08), dens**2+nz(.07), (1-moist)*.6+nz(.08)]),
        "env": np.column_stack([dtemp*.6+nz(.1), moist*.8+nz(.1), size*.3+nz(.12),
            soft*.2+nz(.12), rough*.2+nz(.12), dens*.3+nz(.12)]),
    }


def apply_fault_block(x, kind, rng):
    """區塊內故障型態與嚴重度固定（遮蔽遮罩仍逐樣本，屬該故障本質）。"""
    x = x.copy()
    n, d = x.shape
    if kind == "clean":
        pass
    elif kind == "noise":
        x += rng.normal(0, rng.uniform(.25, .65), (n, d))
    elif kind == "occlusion":
        x = np.where(rng.random((n, d)) < .5, 0.0, x)
    elif kind == "gain":
        x *= rng.uniform(.15, .45)
    elif kind == "clip":
        x = np.clip(x * 2.2, -.4, .9)
    elif kind == "drift":
        ramp = np.linspace(0, 1, d)[None, :]
        x += ramp * rng.uniform(.5, 1.0) * rng.choice([-1, 1])
    elif kind == "swap":
        x = x[:, rng.permutation(d)]
    else:
        raise ValueError(kind)
    return x


def stream_scenario(name, n, rng):
    # 潛變量隨機漫步（反射邊界），緩慢漂移
    L = np.empty((n, 6))
    L[0] = rng.random(6)
    for t in range(1, n):
        v = L[t - 1] + rng.normal(0, 0.02, 6)
        L[t] = np.where(v < 0, -v, np.where(v > 1, 2 - v, v))
    clean = clean_from_latent(L, rng)
    out = {m: v.copy() for m, v in clean.items()}
    blocks = [(s, min(s + BLOCK_LEN, n)) for s in range(0, n, BLOCK_LEN)]

    if name == "multi_fail":
        for m in ["vision", "audio"]:
            for s, e in blocks:
                kind = rng.choice(["noise", "occlusion", "gain", "clip"])
                out[m][s:e] = apply_fault_block(clean[m][s:e], kind, rng)
    elif name == "correlated":
        for s, e in blocks:
            sev = rng.random()
            sig_v = 0.05 + 0.6 * sev
            sig_a = 0.05 + 0.6 * (0.8 * sev + 0.2 * rng.random())
            out["vision"][s:e] = clean["vision"][s:e] + rng.normal(0, sig_v, clean["vision"][s:e].shape)
            out["audio"][s:e] = clean["audio"][s:e] + rng.normal(0, sig_a, clean["audio"][s:e].shape)
    elif name == "legit_disagree":
        delta = np.empty(n)
        for s, e in blocks:
            delta[s:e] = rng.uniform(.6, 1.2) * rng.choice([-1, 1])
        clean["env"][:, 0] += delta * .6
        clean["tactile"][:, 3] += delta
        out = {m: v.copy() for m, v in clean.items()}
    elif name == "unknown_fault":
        for m in MODS:
            for s, e in blocks:
                kind = rng.choice(["clean", "occlusion", "gain", "clip", "drift", "swap"],
                                   p=[.4, .12, .12, .12, .12, .12])
                out[m][s:e] = apply_fault_block(clean[m][s:e], kind, rng)
    elif name == "no_clean_ref":
        for m in MODS:
            for s, e in blocks:
                out[m][s:e] = clean[m][s:e] + rng.normal(
                    0, rng.uniform(.25, .65), clean[m][s:e].shape)
    else:
        raise ValueError(name)
    rel = {m: R3.rel_of(clean[m], out[m]) for m in MODS}
    return clean, out, rel


# ---------- 執行 ----------
def diagnostics(diag, true_rel):
    """閘門診斷：衝突率、平均 w_c、選錯邊率（衝突且真值較接近被拒專家）。"""
    out = {}
    for m in MODS:
        d, w, cf = diag[m]["d"], diag[m]["w_c"], diag[m]["cf"]
        conflict = cf > 0.5
        err_q = np.abs(diag[m]["q"] - true_rel[m])
        err_c = np.abs(diag[m]["c"] - true_rel[m])
        chose_c = w > 0.5
        wrong = conflict & ((chose_c & (err_q < err_c)) | (~chose_c & (err_c < err_q)))
        out[m] = {
            "conflict_rate": float(conflict.mean()),
            "mean_w_c": float(w.mean()),
            "mean_abs_d": float(np.abs(d).mean()),
            "wrong_side_rate_in_conflict": float(wrong.sum() / conflict.sum()) if conflict.any() else None,
            "big_err_rate": None,  # 由呼叫端以 v2 估計填入
        }
    return out


def run_seed(seed):
    rng = np.random.default_rng(seed)
    clean_tr = R3.generate_clean(4000, rng)
    fault_tr, rel_tr, _ = R3.inject_independent(clean_tr, rng, ["clean", "noise"])
    clean_val = R3.generate_clean(2000, rng)
    fault_val, rel_val, _ = R3.inject_independent(clean_val, rng, ["clean", "noise"])
    assessors = R3.Assessors().fit(clean_tr, fault_tr, rel_tr, fault_val, rel_val, seed)
    down_W = R3.ridge_fit(R3.downstream_x(fault_tr, rel_tr), clean_tr["tactile"])
    v2 = V2(assessors, fault_val)
    scales = {"sigma_d": v2.sigma_d, "d_q90": v2.d_q90, "A0": v2.A0}

    # 驗證集（clean+noise）上 v2 與兩專家的 MAE：只作尺度合理性記錄，不調參
    est_val, _, _, _ = v2.estimate(fault_val, "v2")
    val_mae = {"v2": float(np.mean([np.abs(est_val[m] - rel_val[m]).mean() for m in MODS]))}
    for meth in ["iwwa", "iwwa_no_consistency", "iwwa_no_quality", "consistency"]:
        e, _, _ = assessors.estimate(fault_val, meth)
        val_mae[meth] = float(np.mean([np.abs(e[m] - rel_val[m]).mean() for m in MODS]))

    iid, diag_all = {}, {}
    for scen in SCENARIOS:  # rng 順序與第三輪相同 => 同資料逐種子配對
        clean, data, true_rel = R3.scenario_data(scen, 2000, rng)
        iid[scen] = {}
        for method in IID_METHODS:
            if method == "oracle":
                est, lo, hi = true_rel, true_rel, true_rel
            elif method.startswith("v2"):
                est, lo, hi, diag = v2.estimate(data, method)
                if method == "v2":
                    dg = diagnostics(diag, true_rel)
                    for m in MODS:
                        dg[m]["big_err_rate"] = float((np.abs(est[m] - true_rel[m]) > 0.4).mean())
                    diag_all[scen] = dg
            else:
                est, lo, hi = assessors.estimate(data, method)
            iid[scen][method] = R3.evaluate(est, lo, hi, true_rel, clean, data, down_W)

    stream = {}
    for scen in SCENARIOS:
        clean, data, true_rel = stream_scenario(scen, 2000, rng)
        stream[scen] = {}
        for method in STREAM_METHODS:
            if method == "oracle":
                est, lo, hi = true_rel, true_rel, true_rel
            elif method == "v2":
                est, lo, hi, _ = v2.estimate(data, "v2")
            elif method == "v2_filtered":
                est, lo, hi, diag_s = v2.estimate(data, "v2")
                est, lo, hi = ewma_filter(est, diag_s)
            else:
                est, lo, hi = assessors.estimate(data, method)
            stream[scen][method] = R3.evaluate(est, lo, hi, true_rel, clean, data, down_W)
    return {"scales": scales, "val_mae": val_mae, "iid": iid, "stream": stream, "diag": diag_all}


def summarize(runs, part, methods):
    summary, paired = {}, {}
    for scen in SCENARIOS:
        summary[scen] = {}
        for method in methods:
            summary[scen][method] = {}
            for metric in ["rel_mae", "fault_auroc", "false_alarm_rate", "ece",
                           "coverage90", "interval_width", "tactile_mse"]:
                vals = [r[part][scen][method][metric] for r in runs
                        if r[part][scen][method][metric] is not None]
                summary[scen][method][metric] = (
                    {"mean": round(float(np.mean(vals)), 4),
                     "std": round(float(np.std(vals)), 4), "n_seeds": len(vals)}
                    if vals else None)
            summary[scen][method]["mae_by_mod"] = {
                m: round(float(np.mean([r[part][scen][method]["mae_by_mod"][m] for r in runs])), 4)
                for m in MODS}
        paired[scen] = {}
        focus = "v2_filtered" if part == "stream" else "v2"
        for other in methods:
            if other in (focus, "oracle"):
                continue
            paired[scen][f"{focus}_minus_{other}"] = {}
            for metric in ["rel_mae", "coverage90", "interval_width"]:
                diffs = np.array([r[part][scen][focus][metric] - r[part][scen][other][metric]
                                  for r in runs])
                se = diffs.std(ddof=1) / np.sqrt(len(diffs))
                paired[scen][f"{focus}_minus_{other}"][metric] = {
                    "mean_diff": round(float(diffs.mean()), 4),
                    "ci95": [round(float(diffs.mean() - 1.96 * se), 4),
                             round(float(diffs.mean() + 1.96 * se), 4)]}
    return summary, paired


if __name__ == "__main__":
    seeds = list(range(10))
    runs = [run_seed(s) for s in seeds]
    iid_summary, iid_paired = summarize(runs, "iid", IID_METHODS)
    stream_summary, stream_paired = summarize(runs, "stream", STREAM_METHODS)
    diag_summary = {}
    for scen in SCENARIOS:
        diag_summary[scen] = {}
        for m in MODS:
            diag_summary[scen][m] = {}
            for k in ["conflict_rate", "mean_w_c", "mean_abs_d",
                      "wrong_side_rate_in_conflict", "big_err_rate"]:
                vals = [r["diag"][scen][m][k] for r in runs if r["diag"][scen][m][k] is not None]
                diag_summary[scen][m][k] = round(float(np.mean(vals)), 4) if vals else None
    result = {
        "seeds": seeds, "scenarios": SCENARIOS,
        "prior_constants": {"ALPHA_GATE": ALPHA_GATE, "BETA_A": BETA_A,
                            "WIDEN_GATE_UNC": WIDEN_GATE_UNC, "WIDEN_OOD": WIDEN_OOD,
                            "SHRINK_COEF": SHRINK_COEF, "EWMA_ALPHA": EWMA_ALPHA,
                            "JUMP_THRESH": JUMP_THRESH, "BLOCK_LEN": BLOCK_LEN},
        "scales_by_seed": [r["scales"] for r in runs],
        "val_mae_by_seed": [r["val_mae"] for r in runs],
        "iid_summary": iid_summary, "iid_paired": iid_paired,
        "stream_summary": stream_summary, "stream_paired": stream_paired,
        "diag_summary": diag_summary,
        "runs": [{k: r[k] for k in ["iid", "stream", "diag"]} for r in runs],
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "reliability_repair_results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)

    for part, summary, methods in [("IID", iid_summary, IID_METHODS),
                                   ("STREAM", stream_summary, STREAM_METHODS)]:
        for scen in SCENARIOS:
            print(f"\n== {part} {scen} ==")
            print(f"{'method':<24}{'MAE':>8}{'AUROC':>8}{'FAR':>8}{'ECE':>8}{'Cov90':>8}{'Width':>8}{'MSE':>9}")
            for method in methods:
                s = summary[scen][method]
                def g(k, s=s):
                    return f"{s[k]['mean']:.3f}" if s[k] else "  -  "
                print(f"{method:<24}{g('rel_mae'):>8}{g('fault_auroc'):>8}"
                      f"{g('false_alarm_rate'):>8}{g('ece'):>8}{g('coverage90'):>8}"
                      f"{g('interval_width'):>8}{g('tactile_mse'):>9}")
    print("\n尺度（10 種子平均）:", {k: round(float(np.mean([r['scales'][k] for r in runs])), 4)
                                     for k in runs[0]["scales"]})
    print("驗證集 MAE（平均）:", {k: round(float(np.mean([r['val_mae'][k] for r in runs])), 4)
                                   for k in runs[0]["val_mae"]})
    print(f"結果已寫入 {out_path}")
