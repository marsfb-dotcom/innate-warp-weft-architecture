# IWWA H3 加難場景實驗（探索性，預註冊未鎖定，門檻不改）
# 構想與設計：陳彥志 Chen Yen Chih (Taiwan, ROC)｜2026-12-22
# 授權：PolyForm Noncommercial License 1.0.0（非商業免費，商業須授權 marsfb@gmail.com）
# Required Notice: Copyright (c) 2026 Chen Yen Chih (Taiwan, ROC) (陳彥志).
#
# H3 門檻（不改）：接觸事件 AUROC 比單感官基線高 0.05 以上、95% CI 下限 >=0.05、ECE<=0.1。
# 加難（非作弊，理由先寫明）：退化連續變化且多感官同時發生（黑暗程度、吵雜程度、
#   觸覺漂移皆連續）、跨感官衝突（15% 聽覺來自另一物體）、視覺隨機遮擋維度。
#   現實感官退化本來就是連續、多重、會衝突的；v0 的二元黑暗/吵雜太乾淨。
# 可靠度自估：跨感官一致性殘差（P0 模組結論：泛化較穩），推論不給真實可靠度。
# 單感官基線：視覺/聽覺/環境各自單獨，取調參集上最佳者（對 H3 最嚴格）。
# 調參/測試分離：超參數沿用 v0（epochs 等）不調；調參種子 0-2 只用於選單感官基線，
#   測試種子 100-109（10 種子）未參與任何選擇。先驗消融另見 prior_ablation()。
# 重現：python3 h3_hard_scene.py（約數分鐘）
import json, math
import numpy as np
from iwwa_encoder import IWWAEncoder, auroc, platt_fit, ece, MODALITIES

def generate_hard(n, rng):
    L = rng.random((n, 6))
    soft, rough, dens, dtemp, size, moist = [L[:, i] for i in range(6)]
    dark = rng.random(n) ** 1.5          # 連續黑暗程度 0-1
    noisy = rng.random(n) ** 1.5         # 連續吵雜程度
    drift = rng.normal(0, .12, n)        # 觸覺漂移（連續偏移）
    conflict = rng.random(n) < .15       # 聽覺衝突：來自另一物體
    L2 = rng.random((n, 6))
    def nz(s): return rng.normal(0, s, n)
    vision = np.column_stack([soft*.8+nz(.08), rough*.9+nz(.08), (1-dens)*.6+nz(.1),
        size+nz(.05), moist*.7+nz(.09), soft*rough+nz(.1), np.sin(rough*3)+nz(.1),
        dens*size+nz(.1), (1-soft)*.8+nz(.08), moist*size+nz(.1), rough**2+nz(.08), soft**2+nz(.08)])
    vision *= (1 - .55*dark)[:, None]                       # 黑暗同時衰減訊號
    vision += rng.normal(0, 1, vision.shape) * (.04 + .6*dark)[:, None]
    occ = rng.random(vision.shape) < (.35*dark)[:, None]    # 隨機遮擋維度
    vision = np.where(occ, 0.0, vision)
    tactile_true = np.column_stack([soft+nz(.05), rough+nz(.05), dens*.8+nz(.06), dtemp+nz(.05),
        moist*.9+nz(.06), soft*moist+nz(.07), rough*soft+nz(.07), size*.7+nz(.06),
        (1-soft)*dens+nz(.07), np.cos(rough*2)+nz(.08)])
    tactile = tactile_true + drift[:, None]                 # 觀測觸覺含漂移
    def audio_of(soft, rough, dens, size, moist):
        return np.column_stack([dens*1.2-size*.5+nz(.07), (1-soft)*.9+nz(.07), dens*soft+nz(.08),
            size+nz(.06), rough*.5+nz(.08), moist*.4+nz(.08), dens**2+nz(.07), (1-moist)*.6+nz(.08)])
    audio = audio_of(soft, rough, dens, size, moist)
    audio_c = audio_of(L2[:,0], L2[:,1], L2[:,2], L2[:,4], L2[:,5])
    audio = np.where(conflict[:, None], audio_c, audio)
    audio += rng.normal(0, 1, audio.shape) * (.04 + .55*noisy)[:, None]
    env = np.column_stack([dtemp*.6+nz(.1), moist*.8+nz(.1), size*.3+nz(.12),
        soft*.2+nz(.12), rough*.2+nz(.12), dens*.3+nz(.12)])
    data = {"vision": vision, "tactile": tactile, "audio": audio, "env": env}
    rel_true = {"vision": np.clip(1-.8*dark, .05, 1), "audio": np.clip(np.where(conflict, .15, 1-.75*noisy), .05, 1),
                "tactile": np.clip(1-2.5*np.abs(drift), .05, 1), "env": np.full(n, .7)}
    logit = 3*soft + 3*moist - 2.5*rough - 1.8
    contact = (rng.random(n) < 1/(1+np.exp(-logit))).astype(int)
    return data, rel_true, contact, tactile_true

# ---- 可靠度自估：跨感官一致性殘差（P0 結論）----
def ridge_fit(X, Y, alpha=10.0):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    return np.linalg.solve(Xb.T@Xb + alpha*np.eye(Xb.shape[1]), Xb.T@Y)
def ridge_pred(W, X): return np.hstack([X, np.ones((len(X), 1))]) @ W

class RelSelfEst:
    def fit(self, data, rel_true):
        self.cross, self.c = {}, {}
        for m in ["vision", "audio", "tactile"]:
            others = np.hstack([data[o] for o in MODALITIES if o != m])
            self.cross[m] = ridge_fit(others, data[m])
            resid = np.mean((data[m] - ridge_pred(self.cross[m], others))**2, axis=1)
            self.c[m] = min([.01,.02,.05,.1,.2,.5],
                            key=lambda c: np.abs(np.clip(1/(1+resid/c),.05,1)-rel_true[m]).mean())
        return self
    def estimate(self, data):
        rel = {"env": np.full(len(data["env"]), .7)}
        for m in ["vision", "audio", "tactile"]:
            others = np.hstack([data[o] for o in MODALITIES if o != m])
            resid = np.mean((data[m] - ridge_pred(self.cross[m], others))**2, axis=1)
            rel[m] = np.clip(1/(1+resid/self.c[m]), .05, 1)
        return rel

def strip_tactile(data):
    d = dict(data); d["tactile"] = np.zeros_like(data["tactile"]); return d
def contact_score(p): return p[:,0] + p[:,4] - p[:,1]

class RidgeRel:
    def _x(self, data, rel):
        parts = []
        for m in ["vision", "audio", "env"]:
            parts += [data[m], data[m]*rel[m][:, None]]
        parts.append(np.column_stack([rel[m] for m in ["vision","audio","env"]]))
        return np.hstack(parts)
    def fit(self, data, rel):
        self.W = ridge_fit(self._x(data, rel), data["tactile"], alpha=1.0); return self
    def predict(self, data, rel): return ridge_pred(self.W, self._x(data, rel))

def run_seed(seed, n_train=6000, epochs=200):
    rng = np.random.default_rng(seed)
    tr, tr_rel, _, _ = generate_hard(n_train, rng)
    te, te_rel, te_c, te_tac_true = generate_hard(3000, rng)
    cal, cal_rel, cal_c, _ = generate_hard(3000, rng)
    est = RelSelfEst().fit(tr, tr_rel)
    tr_est, te_est, cal_est = est.estimate(tr), est.estimate(te), est.estimate(cal)
    out = {}
    # IWWA 全感官（自估可靠度訓練＋推論）
    model = IWWAEncoder(seed=seed).fit(tr, tr_est, epochs=epochs, seed=seed)
    def iwwa_eval(mode, present, rel_te, rel_cal):
        p, *_ = model.predict_masked(strip_tactile(te), rel_te, "tactile", mode, present)
        pc, *_ = model.predict_masked(strip_tactile(cal), rel_cal, "tactile", mode, present)
        calib = platt_fit(contact_score(pc), cal_c)
        return {"auroc": auroc(contact_score(p), te_c),
                "ece": ece(calib(contact_score(p)), te_c),
                "mse": float(np.mean((p-te_tac_true)**2))}
    out["iwwa_full_selfest"] = iwwa_eval("trust_gate", None, te_est, cal_est)
    out["iwwa_full_oracle"] = iwwa_eval("trust_gate", None, te_rel, cal_rel)
    out["iwwa_average_selfest"] = iwwa_eval("average", None, te_est, cal_est)
    for m in ["vision", "audio", "env"]:
        out[f"iwwa_{m}_only"] = iwwa_eval("trust_gate", [m], te_est, cal_est)
    # 嶺迴歸強基線（自估可靠度）
    ridge = RidgeRel().fit(tr, tr_est)
    p = ridge.predict(te, te_est); pc = ridge.predict(cal, cal_est)
    calib = platt_fit(contact_score(pc), cal_c)
    out["ridge_selfest"] = {"auroc": auroc(contact_score(p), te_c),
                            "ece": ece(calib(contact_score(p)), te_c),
                            "mse": float(np.mean((p-te_tac_true)**2))}
    out["rel_est_mae"] = float(np.mean([np.abs(te_est[m]-te_rel[m]).mean()
                                        for m in ["vision","audio","tactile"]]))
    return out

def prior_ablation(seed, sizes=(500, 1000, 2000, 4000)):
    """先驗載入版 vs 無先驗：先驗＝先以乾淨小資料預訓練編碼器（模擬先天先驗），
    再以有限加難資料微調；無先驗直接以同量資料訓練。量測樣本效率（H2 方向）。"""
    rng = np.random.default_rng(seed)
    # 乾淨先驗資料：退化趨近零的同生成器近似（以 rel 全高、無衝突的簡化版代替：
    # 直接用 generate_hard 但種子固定且只取 rel 高的子集，誠實標示為近似）
    prior_data, prior_rel, _, _ = generate_hard(8000, rng)
    keep = (prior_rel["vision"] > .85) & (prior_rel["audio"] > .85)
    prior_data = {m: v[keep][:2000] for m, v in prior_data.items()}
    prior_rel = {m: v[keep][:2000] for m, v in prior_rel.items()}
    te, te_rel, te_c, te_tac = generate_hard(3000, rng)
    res = {}
    for n in sizes:
        tr, tr_rel, _, _ = generate_hard(n, rng)
        est = RelSelfEst().fit(tr, tr_rel); tr_est, te_est = est.estimate(tr), est.estimate(te)
        m1 = IWWAEncoder(seed=seed).fit(tr, tr_est, epochs=150, seed=seed)
        p1, *_ = m1.predict_masked(strip_tactile(te), te_est, "tactile")
        m2 = IWWAEncoder(seed=seed).fit(prior_data, prior_rel, epochs=100, seed=seed)
        m2.fit(tr, tr_est, epochs=150, seed=seed)
        p2, *_ = m2.predict_masked(strip_tactile(te), te_est, "tactile")
        res[str(n)] = {"no_prior_mse": float(np.mean((p1-te_tac)**2)),
                       "prior_mse": float(np.mean((p2-te_tac)**2)),
                       "no_prior_auroc": auroc(contact_score(p1), te_c),
                       "prior_auroc": auroc(contact_score(p2), te_c)}
    return res

def paired_ci(diffs):
    d = np.array(diffs); n = len(d)
    t = {2:4.303, 4:2.776, 9:2.262}.get(n-1, 1.96)
    h = t * d.std(ddof=1) / math.sqrt(n)
    return float(d.mean()), [float(d.mean()-h), float(d.mean()+h)]

if __name__ == "__main__":
    tune = [run_seed(s) for s in [0, 1, 2]]
    singles = ["iwwa_vision_only", "iwwa_audio_only", "iwwa_env_only"]
    best_single = max(singles, key=lambda m: np.mean([r[m]["auroc"] for r in tune]))
    print("調參集最佳單感官基線:", best_single,
          {m: round(float(np.mean([r[m]["auroc"] for r in tune])), 4) for m in singles})
    test = [run_seed(s) for s in range(100, 110)]
    summary = {}
    for name in test[0]:
        if name == "rel_est_mae":
            summary[name] = round(float(np.mean([r[name] for r in test])), 4); continue
        summary[name] = {k: {"mean": round(float(np.mean([r[name][k] for r in test])), 4),
                             "std": round(float(np.std([r[name][k] for r in test])), 4)}
                         for k in test[0][name]}
    diffs = [r["iwwa_full_selfest"]["auroc"] - r[best_single]["auroc"] for r in test]
    mean, ci = paired_ci(diffs)
    summary["H3"] = {"best_single_baseline": best_single, "auroc_diff_mean": round(mean, 4),
                     "ci95": [round(x, 4) for x in ci],
                     "ece_mean": summary["iwwa_full_selfest"]["ece"]["mean"],
                     "threshold": "diff>=0.05 且 CI下限>=0.05 且 ECE<=0.1",
                     "pass": bool(mean >= .05 and ci[0] >= .05 and summary["iwwa_full_selfest"]["ece"]["mean"] <= .1)}
    diffs_r = [r["iwwa_full_selfest"]["auroc"] - r["ridge_selfest"]["auroc"] for r in test]
    mr, cir = paired_ci(diffs_r)
    summary["iwwa_vs_ridge_auroc"] = {"mean_diff": round(mr, 4), "ci95": [round(x, 4) for x in cir]}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    prior = [prior_ablation(s) for s in [200, 201, 202]]
    prior_summary = {}
    for n in prior[0]:
        prior_summary[n] = {k: round(float(np.mean([r[n][k] for r in prior])), 4) for k in prior[0][n]}
    print("先驗消融:", json.dumps(prior_summary, ensure_ascii=False, indent=2))
    json.dump({"tuning_best_single": best_single, "test_seeds": list(range(100, 110)),
               "summary": summary, "runs": test, "prior_ablation": prior_summary,
               "prior_runs": prior},
              open("h3_hard_scene_results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
