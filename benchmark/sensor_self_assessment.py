# IWWA 1.5 P0：Sensor Self-Assessment（感官自我評估）最小可驗證版
# 構想與設計：陳彥志 Chen Yen Chih (Taiwan, ROC)｜2026-12-22
# 授權：PolyForm Noncommercial License 1.0.0（非商業免費，商業須授權 marsfb@gmail.com）
# Required Notice: Copyright (c) 2026 Chen Yen Chih (Taiwan, ROC) (陳彥志).
#
# 問題：推論時不給資料生成器的真實可靠度，系統能否由訊號本身估計可靠度？
# 作法：乾淨模擬訊號注入故障（已知：高斯噪聲；未知：遮擋/增益衰減/掉線/截斷，
#       訓練未見），估計器以訊號品質特徵＋跨感官一致性殘差做嶺迴歸。
#       真實可靠度由失真量定義 rel=1/(1+MSE_distortion/0.1)，僅供訓練監督與評分，
#       推論時估計器看不到。下游任務：以估計可靠度做遮觸覺預測（嶺迴歸融合）。
# 對照：固定可靠度 0.7／先知（真實）可靠度／傳統單特徵品質估計／自我評估。
# 誠實聲明：模擬資料；估計器訓練用了故障標籤（監督式），未知故障為泛化測試；
#           不代表真實感測器性能。重現：python3 sensor_self_assessment.py
import json
import numpy as np

MODS = ["vision", "audio", "env"]
DIMS = {"vision": 12, "audio": 8, "env": 6, "tactile": 10}

def generate_clean(n, rng):
    L = rng.random((n, 6))
    soft, rough, dens, dtemp, size, moist = [L[:, i] for i in range(6)]
    def nz(s): return rng.normal(0, s, n)
    vision = np.column_stack([soft*.8+nz(.08), rough*.9+nz(.08), (1-dens)*.6+nz(.1),
        size+nz(.05), moist*.7+nz(.09), soft*rough+nz(.1), np.sin(rough*3)+nz(.1),
        dens*size+nz(.1), (1-soft)*.8+nz(.08), moist*size+nz(.1), rough**2+nz(.08), soft**2+nz(.08)])
    tactile = np.column_stack([soft+nz(.05), rough+nz(.05), dens*.8+nz(.06), dtemp+nz(.05),
        moist*.9+nz(.06), soft*moist+nz(.07), rough*soft+nz(.07), size*.7+nz(.06),
        (1-soft)*dens+nz(.07), np.cos(rough*2)+nz(.08)])
    audio = np.column_stack([dens*1.2-size*.5+nz(.07), (1-soft)*.9+nz(.07), dens*soft+nz(.08),
        size+nz(.06), rough*.5+nz(.08), moist*.4+nz(.08), dens**2+nz(.07), (1-moist)*.6+nz(.08)])
    env = np.column_stack([dtemp*.6+nz(.1), moist*.8+nz(.1), size*.3+nz(.12),
        soft*.2+nz(.12), rough*.2+nz(.12), dens*.3+nz(.12)])
    return {"vision": vision, "tactile": tactile, "audio": audio, "env": env}

def inject(data, rng, fault_set):
    """回傳 (故障後資料, 真實可靠度 dict, 故障標籤 dict)。env 不注入故障。"""
    out = {m: v.copy() for m, v in data.items()}
    rel, lab = {}, {}
    for m in ["vision", "audio"]:
        n, d = data[m].shape
        kind = rng.choice(fault_set, size=n, p=[.4] + [.6/(len(fault_set)-1)]*(len(fault_set)-1))
        x = out[m]
        for k in fault_set:
            idx = kind == k
            if not idx.any() or k == "clean": continue
            if k == "noise":
                s = rng.uniform(.25, .65, idx.sum())
                x[idx] += rng.normal(0, 1, (idx.sum(), d)) * s[:, None]
            elif k == "occlusion":      # 未知：半數維度歸零（遮擋/掉線）
                mask = rng.random((idx.sum(), d)) < .5
                x[idx] = np.where(mask, 0.0, x[idx])
            elif k == "gain":           # 未知：增益衰減
                x[idx] *= rng.uniform(.15, .45, idx.sum())[:, None]
            elif k == "clip":           # 未知：截斷飽和
                x[idx] = np.clip(x[idx] * 2.2, -.4, .9)
        mse = np.mean((x - data[m])**2, axis=1)
        rel[m] = np.clip(1/(1 + mse/0.1), .05, 1)
        lab[m] = kind
    rel["env"] = np.full(len(data["env"]), .7)
    return out, rel, lab

def ridge_fit(X, Y, alpha=1.0):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    return np.linalg.solve(Xb.T @ Xb + alpha*np.eye(Xb.shape[1]), Xb.T @ Y)
def ridge_pred(W, X):
    return np.hstack([X, np.ones((len(X), 1))]) @ W

class SelfAssessor:
    """特徵：訊號統計（平均絕對值、跨維標準差、超界比例、相鄰維差）
    ＋跨感官一致性殘差（由其他感官預測本感官的誤差）。"""
    def _cross_fit(self, clean):
        self.cross = {}
        for m in ["vision", "audio"]:
            others = np.hstack([clean[o] for o in MODS if o != m])
            self.cross[m] = ridge_fit(others, clean[m], alpha=10.0)
    def features(self, data, m):
        x = data[m]
        others = np.hstack([data[o] for o in MODS if o != m])
        resid = np.mean((x - ridge_pred(self.cross[m], others))**2, axis=1)
        return np.column_stack([np.abs(x).mean(1), x.std(1), (np.abs(x) > 1.2).mean(1),
                                np.abs(np.diff(x, axis=1)).mean(1), resid, np.sqrt(resid)])
    def fit(self, clean, faulty, rel):
        self._cross_fit(clean)
        self.W = {m: ridge_fit(self.features(faulty, m), rel[m][:, None], alpha=1.0)
                  for m in ["vision", "audio"]}
        # 一致性版：只用跨感官殘差，rel=1/(1+resid/c)，c 以訓練集 MAE 網格選
        self.cons_c = {}
        for m in ["vision", "audio"]:
            resid = self.features(faulty, m)[:, 4]
            self.cons_c[m] = min([.01,.02,.05,.1,.2,.5],
                key=lambda c: np.abs(np.clip(1/(1+resid/c),.05,1)-rel[m]).mean())
        # 傳統基線：只用單一訊號能量特徵
        self.Wt = {m: ridge_fit(np.abs(faulty[m]).mean(1, keepdims=True), rel[m][:, None])
                   for m in ["vision", "audio"]}
        return self
    def estimate(self, data, mode="self"):
        rel = {"env": np.full(len(data["env"]), .7)}
        for m in ["vision", "audio"]:
            if mode == "self":
                r = ridge_pred(self.W[m], self.features(data, m))[:, 0]
            elif mode == "traditional":
                r = ridge_pred(self.Wt[m], np.abs(data[m]).mean(1, keepdims=True))[:, 0]
            elif mode == "consistency":
                r = 1/(1 + self.features(data, m)[:, 4]/self.cons_c[m])
            elif mode == "fixed":
                r = np.full(len(data[m]), .7)
            rel[m] = np.clip(r, .05, 1)
        return rel

def downstream_x(data, rel):
    parts = []
    for m in MODS:
        parts += [data[m], data[m] * rel[m][:, None]]
    parts.append(np.column_stack([rel[m] for m in MODS]))
    return np.hstack(parts)

def auroc(scores, labels):
    order = np.argsort(scores); ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores)+1)
    pos = labels == 1
    return float((ranks[pos].sum() - pos.sum()*(pos.sum()+1)/2) / (pos.sum()*(~pos).sum()))

def run_seed(seed):
    rng = np.random.default_rng(seed)
    tr_clean = generate_clean(4000, rng)
    tr_fault, tr_rel, _ = inject(tr_clean, rng, ["clean", "noise"])       # 已知故障訓練
    assessor = SelfAssessor().fit(tr_clean, tr_fault, tr_rel)
    down_W = ridge_fit(downstream_x(tr_fault, tr_rel), tr_clean["tactile"])  # 下游以先知可靠度訓練
    out = {}
    for split, faults in [("known_faults", ["clean", "noise"]),
                          ("unknown_faults", ["clean", "occlusion", "gain", "clip"])]:
        te_clean = generate_clean(2000, rng)
        te_fault, te_rel, te_lab = inject(te_clean, rng, faults)
        out[split] = {}
        for mode in ["fixed", "traditional", "self", "consistency", "oracle"]:
            est = te_rel if mode == "oracle" else assessor.estimate(te_fault, mode)
            mae = float(np.mean([np.abs(est[m] - te_rel[m]).mean() for m in ["vision", "audio"]]))
            fault_lab = np.concatenate([(te_rel[m] < .5).astype(int) for m in ["vision", "audio"]])
            fault_score = np.concatenate([1 - est[m] for m in ["vision", "audio"]])
            pred = ridge_pred(down_W, downstream_x(te_fault, est))
            mse = float(np.mean((pred - te_clean["tactile"])**2))
            bad = (te_rel["vision"] < .5) | (te_rel["audio"] < .5)
            mse_bad = float(np.mean((pred[bad] - te_clean["tactile"][bad])**2))
            out[split][mode] = {"rel_mae": round(mae, 4),
                                "fault_auroc": round(auroc(fault_score, fault_lab), 4) if fault_lab.sum() else None,
                                "tactile_mse": round(mse, 4), "tactile_mse_faulty": round(mse_bad, 4)}
        # 未知故障逐類 MAE（失敗案例定位）
        if split == "unknown_faults":
            est = assessor.estimate(te_fault, "self")
            per = {}
            for m in ["vision", "audio"]:
                for k in ["occlusion", "gain", "clip"]:
                    idx = te_lab[m] == k
                    per[f"{m}_{k}"] = round(float(np.abs(est[m][idx] - te_rel[m][idx]).mean()), 4)
            out[split]["self_mae_by_fault"] = per
    return out

if __name__ == "__main__":
    seeds = [0, 1, 2, 3, 4]
    runs = [run_seed(s) for s in seeds]
    summary = {}
    for split in runs[0]:
        summary[split] = {}
        for mode in runs[0][split]:
            if mode == "self_mae_by_fault":
                summary[split][mode] = {k: round(float(np.mean([r[split][mode][k] for r in runs])), 4)
                                        for k in runs[0][split][mode]}
                continue
            summary[split][mode] = {k: {"mean": round(float(np.mean([r[split][mode][k] for r in runs])), 4),
                                        "std": round(float(np.std([r[split][mode][k] for r in runs])), 4)}
                                    for k in runs[0][split][mode]}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    json.dump({"seeds": seeds, "summary": summary, "runs": runs},
              open("sensor_self_assessment_results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
