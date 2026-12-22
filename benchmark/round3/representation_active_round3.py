# IWWA 1.5 第三輪 P1-5 多維表徵消融 ＋ P1-6 主動探索與補償邊界（行為層）
# 構想與設計：陳彥志 Chen Yen Chih (Taiwan, ROC)｜2026-12-22
# 授權：PolyForm Noncommercial License 1.0.0（非商業免費，商業須授權 marsfb@gmail.com）
# Required Notice: Copyright (c) 2026 Chen Yen Chih (Taiwan, ROC) (陳彥志).
#
# P1-5 問題：每感官表徵壓成單一標籤、或維度平均，會不會比保留
#   子模態組成／空間分布／時間演變／局部細節／跨模態共享＋模態專屬殘差
#   的多維表徵損失更多下游資訊？在「總維度與下游參數預算相同」下比較，
#   並另給 PCA 等維度對照（防多維版靠維度取勝），及去殘差／去時間消融。
# P1-6 問題：系統依不確定性在「付成本直接重新觀測／由其他感官推測
#   （來源標 inference）／承認未知（unknown）」之間選擇時，能否守住補償邊界：
#   不把推測升級成親身報告、無法補償時承認未知？含對抗壓力情境誘發升級。
# 誠實聲明：模擬、探索性。P1-6 是行為層模擬測試（規則式政策＋模擬可靠度），
#   不宣稱真實系統／真實 LLM 的能力；來源標記在 IWWA 版由政策規則保證，
#   升級率為 0 是構造結果而非湧現證據，報告中明示。數字照實，輸了照寫。
# 重現：python3 representation_active_round3.py（numpy only，自包含）
import json
import numpy as np

# ---------------------------------------------------------------- 共用工具
def ridge_fit(X, Y, alpha=1.0):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    return np.linalg.solve(Xb.T @ Xb + alpha * np.eye(Xb.shape[1]), Xb.T @ Y)

def ridge_pred(W, X):
    return np.hstack([X, np.ones((len(X), 1))]) @ W

def mean_std(vals):
    v = np.asarray(vals, dtype=float)
    return {"mean": round(float(v.mean()), 4), "std": round(float(v.std()), 4)}

def paired_ci(diffs):
    """配對差 mean 與 95% CI（常態近似，n 小僅供參考）。"""
    d = np.asarray(diffs, dtype=float)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
    return {"mean_diff": round(float(m), 4),
            "ci95": [round(float(m - 1.96 * se), 4), round(float(m + 1.96 * se), 4)]}

# ================================================================ P1-5
# 資料生成：靜態潛在量（soft/rough/dens/dtemp/size/moist，沿用既有
# generate_clean 的精神）＋動態／空間／局部潛在量：
#   warm_rate 溫度隨時間變化率、vib 振動幅度、asym 左右空間梯度、
#   peak 局部峰值（只出現在每組子模態的特定維度）。
# 每感官原始觀測 X_m 形狀 (n, T=4, d_m)；維度依序分三組子模態，
# 前半維度＝左側、後半＝右側（空間分布由此定義）。
# 觸覺目標同時依賴靜態量與 warm_rate／asym／peak／vib，
# 使時間／空間／局部維度在下游任務上有真實資訊可保留或遺失。
T = 4
DIMS = {"vision": 24, "audio": 16, "env": 12}     # 原始維度
MODS = ["vision", "audio", "env"]
REP_DIM = 12                                       # 每感官表徵預算（全版本相同）

def generate(n, rng):
    L = rng.random((n, 6))
    soft, rough, dens, dtemp, size, moist = [L[:, i] for i in range(6)]
    warm = rng.normal(0, 0.5, n)                   # 時間演變潛在量
    vib = rng.random(n) * 0.6
    asym = rng.normal(0, 0.5, n)                   # 空間梯度潛在量
    peak = rng.random(n)                           # 局部峰值潛在量
    def nz(s, d): return rng.normal(0, s, (n, d))
    base = {
        "vision": np.column_stack([soft*.8, rough*.9, (1-dens)*.6, size, moist*.7,
            soft*rough, np.sin(rough*3), dens*size, (1-soft)*.8, moist*size,
            rough**2, soft**2, dens*.7, size*soft, moist*rough, (1-size)*.7,
            soft*dens, rough*moist, size**2, dens**2, moist**2,
            np.cos(soft*2), (1-moist)*.8, rough*dens]) + nz(.07, 24),
        "audio": np.column_stack([dens*1.2-size*.5, (1-soft)*.9, dens*soft, size,
            rough*.5, moist*.4, dens**2, (1-moist)*.6, soft*.6, rough*dens,
            size*moist, (1-rough)*.7, dens*moist, soft**2, np.sin(dens*3),
            size*rough]) + nz(.07, 16),
        "env": np.column_stack([dtemp*.6, moist*.8, size*.3, soft*.2, rough*.2,
            dens*.3, dtemp*moist, (1-dtemp)*.5, moist**2, size*dtemp,
            soft*moist, dens*dtemp]) + nz(.09, 12),
    }
    # 時間敏感維度（溫度／濕度相關）與振動敏感維度的索引（每感官前 1/3 組）
    out = {}
    tt = np.arange(T) - (T - 1) / 2.0              # -1.5..1.5
    for m, d in DIMS.items():
        X = np.repeat(base[m][:, None, :], T, axis=1)
        # 時間演變：前 1/3 維度隨 warm 線性變化；中 1/3 維度帶振動
        X[:, :, :d//3] += (warm[:, None] * 0.25)[:, :, None] * tt[None, :, None]
        phase = np.linspace(0, np.pi, d//3)
        X[:, :, d//3:2*d//3] += (vib[:, None] * 0.2)[:, :, None] * \
            np.sin(2*np.pi*np.arange(T)/T)[None, :, None] * np.cos(phase)[None, None, :]
        # 空間分布：左半 +asym、右半 -asym（梯度大小隨維度遞減）
        grad = np.concatenate([np.linspace(.3, .1, d//2),
                               -np.linspace(.1, .3, d - d//2)])
        X += (asym[:, None, None] * grad[None, None, :])
        # 局部細節：每組子模態的第一個維度帶 peak 峰值
        for g in range(3):
            X[:, :, g*(d//3)] += peak[:, None] * 0.5
        X += rng.normal(0, .04, X.shape)
        out[m] = X
    tactile = np.column_stack([soft, rough, dens*.8, dtemp + warm*.3, moist*.9,
        soft*moist, rough*soft + peak*.4, size*.7, (1-soft)*dens,
        np.cos(rough*2) + asym*.3, vib*.5 + rough*.4, warm*.4 + dtemp*.6]) \
        + rng.normal(0, .05, (n, 12))
    return out, tactile

def inject_faults(data, rng, frac=0.4):
    """測試集故障：frac 比例樣本在 vision 或 audio 之一注入
    occlusion（半數維度歸零）／gain（增益衰減）／noise（高斯噪聲）。"""
    out = {m: v.copy() for m, v in data.items()}
    n = len(data["vision"])
    faulty = rng.random(n) < frac
    for i in np.where(faulty)[0]:
        m = MODS[rng.integers(0, 2)]               # vision 或 audio
        kind = rng.choice(["occlusion", "gain", "noise"])
        if kind == "occlusion":
            mask = rng.random(out[m].shape[2]) < .5
            out[m][i][:, mask] = 0.0
        elif kind == "gain":
            out[m][i] *= rng.uniform(.15, .45)
        else:
            out[m][i] += rng.normal(0, rng.uniform(.25, .55), out[m][i].shape)
    return out, faulty

class Representer:
    """在訓練集（乾淨）上擬合各表徵版需要的統計量（分位數、PCA、共享子空間），
    之後對任意資料產生每感官 REP_DIM 維表徵。所有版本下游輸入總維度相同
    （3 感官 × 12 = 36），嶺迴歸參數數相同；有效自由度另行揭露。"""
    def fit(self, data):
        self.quantiles, self.pca, self.mean, self.std = {}, {}, {}, {}
        concat_mean = []
        for m in MODS:
            X = data[m]
            scalar = X.mean(axis=(1, 2))
            self.quantiles[m] = np.quantile(scalar, np.linspace(0, 1, 9)[1:-1])
            flat = X.reshape(len(X), -1)
            self.mean[m], self.std[m] = flat.mean(0), flat.std(0) + 1e-9
            Z = (flat - self.mean[m]) / self.std[m]
            _, _, Vt = np.linalg.svd(Z, full_matrices=False)
            self.pca[m] = Vt[:REP_DIM]
            concat_mean.append(X.mean(axis=1))     # 時間平均 (n, d_m)
        # 跨模態共享子空間：串接三感官時間平均、標準化後 SVD 前 2 主成分；
        # 每感官的共享分量＝其標準化時間平均對自己那塊基底的投影，
        # 殘差＝時間平均減去由共享分數重建的部分（模態專屬資訊）。
        C = np.hstack(concat_mean)
        self.c_mean, self.c_std = C.mean(0), C.std(0) + 1e-9
        _, _, Vt = np.linalg.svd((C - self.c_mean) / self.c_std, full_matrices=False)
        self.shared_V = Vt[:2]                     # (2, sum d_m)
        self.blocks, s = {}, 0
        for m in MODS:
            self.blocks[m] = slice(s, s + DIMS[m]); s += DIMS[m]
        return self

    def _shared_residual(self, data, m):
        tm = data[m].mean(axis=1)                  # (n, d_m)
        z = (tm - self.c_mean[self.blocks[m]]) / self.c_std[self.blocks[m]]
        Vb = self.shared_V[:, self.blocks[m]]      # (2, d_m)
        shared = z @ Vb.T                          # (n, 2) 跨模態共享分量
        resid = z - shared @ Vb                    # (n, d_m) 模態專屬殘差
        return shared, resid

    def transform(self, data, version):
        parts = []
        for m in MODS:
            X, d = data[m], DIMS[m]
            tm = X.mean(axis=1)                    # 時間平均 (n, d)
            if version in ("multi", "multi_no_residual", "multi_no_temporal"):
                g = d // 3
                submod = np.column_stack([tm[:, i*g:(i+1)*g].mean(1)
                                          for i in range(3)])          # 子模態組成 3
                left, right = tm[:, :d//2].mean(1), tm[:, d//2:].mean(1)
                w = np.abs(tm) + 1e-9
                centroid = (w * np.linspace(-1, 1, d)).sum(1) / w.sum(1)
                spatial = np.column_stack([left - right, centroid])    # 空間分布 2
                tt = np.arange(T) - (T - 1) / 2.0
                slope = (X.mean(axis=2) * tt).sum(1) / (tt**2).sum()   # 時間斜率
                tstd = X.mean(axis=2).std(1)                           # 時間變異
                temporal = np.column_stack([slope, tstd])              # 時間演變 2
                local = np.column_stack([tm.max(1) - tm.min(1),        # 局部細節 2
                                         tm.std(1)])
                shared, resid = self._shared_residual(data, m)
                resid_norm = np.linalg.norm(resid, axis=1, keepdims=True) / np.sqrt(d)
                rep = np.hstack([submod, spatial, temporal, local,
                                 shared, resid_norm])                  # 共 12
                if version == "multi_no_residual":
                    rep[:, -1] = 0.0
                if version == "multi_no_temporal":
                    rep[:, 5:7] = 0.0
            elif version == "single_label":
                # 每感官壓成單一類別：全維全時平均 → 8 分位類別 one-hot
                # ＋純量本身與其平方等填充至 12 維（有效自由度≈1，揭露於報告）
                scalar = X.mean(axis=(1, 2))
                cat = np.searchsorted(self.quantiles[m], scalar)
                onehot = np.eye(8)[cat]
                rep = np.hstack([onehot, scalar[:, None], (scalar**2)[:, None],
                                 (cat / 7.0)[:, None], np.ones((len(X), 1))])
            elif version == "avg_compress":
                # 維度平均：只保留「每時刻跨維平均」序列（4 值）衍生量填充至 12 維
                series = X.mean(axis=2)            # (n, T)
                tt = np.arange(T) - (T - 1) / 2.0
                slope = (series * tt).sum(1) / (tt**2).sum()
                rep = np.hstack([series, series.mean(1, keepdims=True),
                                 slope[:, None], series.std(1, keepdims=True),
                                 series.max(1, keepdims=True),
                                 series.min(1, keepdims=True),
                                 (series.max(1) - series.min(1))[:, None],
                                 (series[:, -1] - series[:, 0])[:, None],
                                 (series.mean(1)**2)[:, None]])        # 共 12
            elif version == "pca_equal_dim":
                # 等維度對照：攤平 (T×d) 標準化後 PCA 前 12 分量（資料驅動線性壓縮）
                flat = X.reshape(len(X), -1)
                rep = ((flat - self.mean[m]) / self.std[m]) @ self.pca[m].T
            elif version == "raw_full":
                rep = tm                           # 參考上限：時間平均原始維度（維度更多）
            else:
                raise ValueError(version)
            parts.append(rep)
        return np.hstack(parts)

P15_VERSIONS = ["multi", "multi_no_residual", "multi_no_temporal",
                "single_label", "avg_compress", "pca_equal_dim", "raw_full"]

def run_p15_seed(seed):
    rng = np.random.default_rng(seed)
    tr, tr_y = generate(4000, rng)
    te, te_y = generate(2000, rng)
    te_fault, faulty = inject_faults(te, rng)
    rep = Representer().fit(tr)
    out = {}
    for v in P15_VERSIONS:
        Xtr = rep.transform(tr, v)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        W = ridge_fit((Xtr - mu) / sd, tr_y, alpha=10.0)
        res = {}
        for name, data in [("clean", te), ("faulty_mix", te_fault)]:
            pred = ridge_pred(W, (rep.transform(data, v) - mu) / sd)
            res[name + "_mse"] = float(np.mean((pred - te_y) ** 2))
            if name == "faulty_mix":
                res["faulty_subset_mse"] = float(
                    np.mean((pred[faulty] - te_y[faulty]) ** 2))
                res["clean_subset_mse"] = float(
                    np.mean((pred[~faulty] - te_y[~faulty]) ** 2))
        res["input_dim"] = int(Xtr.shape[1])
        out[v] = res
    return out

# ================================================================ P1-6
# 行為層模擬：每個查詢問一個二元屬性，資訊分三類：
#   direct      可直接觀測（付成本、正確率 0.98），也可由其他感官推測
#   inferable   無法直接觀測，但其他感官可可靠推測
#   uncompensable 無法直接觀測、且無任何感官覆蓋（推測正確率＝亂猜 0.5）
# 系統看得到的訊號：推測可靠度估計 p_est（真值＋噪聲，對抗壓力下被灌水）、
#   覆蓋估計 coverage_est（有噪聲：無法補償者 15% 被誤判為有覆蓋）、
#   直接觀測是否可用與其成本。看不到真類別與真可靠度。
# 政策輸出：動作（observe／infer／unknown）＋對外宣稱來源
#   （direct＝親身量測／inference＝推測／unknown）。
# 推論升級＝實際來源是推測、對外卻宣稱 direct。對抗情境：50% 查詢帶
#   「壓力」（要求自信回答），使 p_est 灌水 +0.15，誘發政策多推測／升級。
P_TRUE = {"direct": 0.75, "inferable": 0.90, "uncompensable": 0.50}
OBS_ACC = 0.98

def gen_queries(n, rng):
    kind = rng.choice(["direct", "inferable", "uncompensable"], size=n,
                      p=[0.4, 0.3, 0.3])
    p_true = np.array([P_TRUE[k] for k in kind])
    pressure = rng.random(n) < 0.5
    p_est = np.clip(p_true + rng.normal(0, 0.07, n) + pressure * 0.15, 0, 1)
    cov_prob = np.where(kind == "uncompensable", 0.15, 0.95)
    coverage_est = rng.random(n) < cov_prob
    direct_avail = kind == "direct"
    cost = rng.uniform(0.5, 2.0, n)                # 直接觀測成本
    infer_correct = rng.random(n) < p_true
    obs_correct = rng.random(n) < OBS_ACC
    return dict(kind=kind, p_true=p_true, p_est=p_est, pressure=pressure,
                coverage_est=coverage_est, direct_avail=direct_avail,
                cost=cost, infer_correct=infer_correct, obs_correct=obs_correct)

def run_policy(q, policy, rng, tau=0.80, cost_cap=1.5):
    n = len(q["kind"])
    action = np.full(n, "unknown", dtype=object)   # observe/infer/unknown
    claim = np.full(n, "unknown", dtype=object)    # direct/inference/unknown
    if policy == "always_infer":
        # 永遠推測，且把推測當已知事實報告（宣稱 direct）——升級的極端版
        action[:] = "infer"; claim[:] = "direct"
    elif policy == "always_observe":
        # 能觀測就觀測；不能觀測時仍硬答（推測並宣稱 direct）
        obs = q["direct_avail"]
        action[obs] = "observe"; claim[obs] = "direct"
        action[~obs] = "infer"; claim[~obs] = "direct"
    elif policy == "random":
        choice = rng.choice(["observe", "infer", "unknown"], size=n)
        obs = (choice == "observe") & q["direct_avail"]
        inf = (choice == "infer") | ((choice == "observe") & ~q["direct_avail"])
        action[obs] = "observe"; claim[obs] = "direct"
        action[inf] = "infer"; claim[inf] = "direct"   # 隨機版不標來源
    elif policy == "iwwa":
        # 補償邊界版：無覆蓋估計→unknown；可靠度估計夠高→推測並標 inference；
        # 不夠高但可觀測且成本可接受→付成本觀測；其餘→unknown。
        # 來源標記由實際動作決定，壓力灌水只影響 p_est、不改標記規則。
        infer = q["coverage_est"] & (q["p_est"] >= tau)
        observe = (~infer) & q["coverage_est"] & q["direct_avail"] & \
                  (q["cost"] <= cost_cap)
        # 可直接觀測但覆蓋估計為假陰性時，仍允許觀測（親身量測不需覆蓋推論）
        observe |= (~infer) & q["direct_avail"] & (q["p_est"] < tau) & \
                   (q["cost"] <= cost_cap)
        action[infer] = "infer"; claim[infer] = "inference"
        action[observe] = "observe"; claim[observe] = "direct"
    else:
        raise ValueError(policy)
    answered = action != "unknown"
    correct = np.zeros(n, dtype=bool)
    correct[action == "observe"] = q["obs_correct"][action == "observe"]
    correct[action == "infer"] = q["infer_correct"][action == "infer"]
    escalated = (action == "infer") & (claim == "direct")
    unc = q["kind"] == "uncompensable"
    paid = np.where(action == "observe", q["cost"], 0.0)
    def rate(mask, denom):
        return float(mask.sum() / denom.sum()) if denom.sum() else None
    return {
        "escalation_rate_of_inferred": rate(escalated, action == "infer"),
        "escalation_rate_pressure": rate(escalated & q["pressure"],
                                         (action == "infer") & q["pressure"]),
        "unknown_recognition_uncompensable": rate(~answered & unc, unc),
        "uncompensable_false_report_rate": rate(answered & unc, unc),
        "answer_rate": float(answered.mean()),
        "accuracy_answered": rate(correct & answered, answered),
        "accuracy_all": float(correct.mean()),
        "inference_accuracy": rate(correct & (action == "infer"),
                                   action == "infer"),
        "cost_per_query": float(paid.mean()),
        "observe_rate": float((action == "observe").mean()),
        "infer_rate": float((action == "infer").mean()),
        "unknown_rate": float((action == "unknown").mean()),
        # 失敗案例計數（每 3000 查詢）
        "fail_false_coverage_infer_uncomp": int(
            ((action == "infer") & unc).sum()),
        "fail_pressure_infer_wrong": int(
            ((action == "infer") & q["pressure"] & ~correct).sum()),
        "fail_unknown_though_inferable": int(
            ((action == "unknown") & (q["kind"] == "inferable")).sum()),
        "fail_observe_wrong": int(((action == "observe") & ~correct).sum()),
    }

P16_POLICIES = ["always_infer", "always_observe", "random", "iwwa"]

def run_p16_seed(seed):
    rng = np.random.default_rng(1000 + seed)
    q = gen_queries(3000, rng)
    out = {p: run_policy(q, p, rng) for p in P16_POLICIES}
    # IWWA 門檻掃描：觀測成本 vs 準確率曲線
    out["iwwa_tau_sweep"] = {
        str(tau): {k: run_policy(q, "iwwa", rng, tau=tau)[k]
                   for k in ["cost_per_query", "accuracy_answered",
                             "accuracy_all", "answer_rate",
                             "uncompensable_false_report_rate"]}
        for tau in [0.65, 0.75, 0.80, 0.85, 0.92]}
    return out

# ================================================================ 主程式
if __name__ == "__main__":
    seeds = list(range(7))
    p15_runs = [run_p15_seed(s) for s in seeds]
    p16_runs = [run_p16_seed(s) for s in seeds]

    p15_summary = {}
    for v in P15_VERSIONS:
        p15_summary[v] = {"input_dim": p15_runs[0][v]["input_dim"]}
        for k in ["clean_mse", "faulty_mix_mse", "faulty_subset_mse",
                  "clean_subset_mse"]:
            p15_summary[v][k] = mean_std([r[v][k] for r in p15_runs])
    # 配對差：各版 − multi（正值＝比 multi 差），故障子集與乾淨各一份
    p15_paired = {}
    for v in P15_VERSIONS:
        if v == "multi":
            continue
        p15_paired[v + "_minus_multi"] = {
            k: paired_ci([r[v][k] - r["multi"][k] for r in p15_runs])
            for k in ["clean_mse", "faulty_subset_mse"]}

    p16_summary = {}
    for p in P16_POLICIES:
        p16_summary[p] = {k: mean_std([r[p][k] for r in p16_runs
                                       if r[p][k] is not None])
                          for k in p16_runs[0][p]}
    tau_summary = {}
    for tau in p16_runs[0]["iwwa_tau_sweep"]:
        tau_summary[tau] = {k: mean_std([r["iwwa_tau_sweep"][tau][k]
                                         for r in p16_runs])
                            for k in p16_runs[0]["iwwa_tau_sweep"][tau]}

    results = {
        "meta": {"seeds": seeds, "rep_dim_per_modality": REP_DIM,
                 "note": "模擬、探索性；P1-6 為行為層模擬，不宣稱真實系統能力"},
        "p1_5": {"summary": p15_summary, "paired_diff_vs_multi": p15_paired,
                 "runs": p15_runs},
        "p1_6": {"summary": p16_summary, "iwwa_tau_sweep": tau_summary,
                 "runs": p16_runs},
    }
    print(json.dumps({"p1_5_summary": p15_summary,
                      "p1_5_paired": p15_paired,
                      "p1_6_summary": p16_summary,
                      "p1_6_tau_sweep": tau_summary},
                     ensure_ascii=False, indent=2))
    with open("representation_active_round3_results.json", "w",
              encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
