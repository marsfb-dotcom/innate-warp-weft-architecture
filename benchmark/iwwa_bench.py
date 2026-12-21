# IWWA-SimTouch-v0：遮觸覺跨感官預測小基準（模擬資料）
# 構想與設計：陳彥志 Chen Yen Chih (Taiwan, ROC)｜2026-12-22
# 授權：PolyForm Noncommercial License 1.0.0（非商業免費，商業須授權）
# Required Notice: Copyright (c) 2026 Chen Yen Chih (Taiwan, ROC) (陳彥志).
#
# 任務：只給視覺、聽覺、環境（與各感官可靠度），預測被遮住的觸覺向量（10 維）。
# 指標：觸覺 MSE（越低越好）、接觸事件 AUROC、ECE；另報告「黑暗子集」MSE。
# 接觸事件分數由預測觸覺以固定規則算出：pred[0] + pred[4] - pred[1]。
# 協議：5 個固定種子；訓練 4000、測試 2000、校準 2000（校準集只用來算 ECE）。
#
# 用法：
#   python3 iwwa_bench.py            # 跑全部參考基線並列表，輸出 bench_results.json
#   python3 iwwa_bench.py --check    # 與 expected_results.json 比對（容差 0.002）
#   你的模型：見 examples/my_model_template.py，傳入 evaluate()
#
# 誠實聲明：資料是模擬的；協調器看到的可靠度近乎先知；本基準不代表真實世界性能。
import json, sys, math
import numpy as np
from iwwa_encoder import (generate, auroc, platt_fit, ece, IWWAEncoder, MODALITIES)

SEEDS = [0, 1, 2, 3, 4]
T975_DF4 = 2.776

def make_split(seed):
    rng = np.random.default_rng(seed)
    tr = generate(4000, rng); te = generate(2000, rng); cal = generate(2000, rng)
    return tr, te, cal

def strip_tactile(data):
    d = dict(data); d["tactile"] = np.zeros_like(data["tactile"]); return d

def contact_score(pred):
    return pred[:, 0] + pred[:, 4] - pred[:, 1]

# ---------------- 參考基線 ----------------
class MeanPredictor:
    name = "mean_predictor"
    def fit(self, data, rel, seed=0): self.m = data["tactile"].mean(0)
    def predict(self, data, rel): return np.tile(self.m, (len(data["vision"]), 1))

class RidgeConcat:
    """非 IWWA 的強基線：把視覺、聽覺、環境（可選：加可靠度與交互項）串接後做嶺迴歸。"""
    def __init__(self, use_rel=False, alpha=1.0):
        self.use_rel = use_rel; self.alpha = alpha
        self.name = "ridge_concat_with_rel" if use_rel else "ridge_concat"
    def _x(self, data, rel):
        parts = []
        for m in ["vision", "audio", "env"]:
            parts.append(data[m])
            if self.use_rel: parts.append(data[m] * rel[m][:, None])
        if self.use_rel: parts.append(np.column_stack([rel[m] for m in ["vision", "audio", "env"]]))
        X = np.hstack(parts)
        return np.hstack([X, np.ones((len(X), 1))])
    def fit(self, data, rel, seed=0):
        X = self._x(data, rel); Y = data["tactile"]
        A = X.T @ X + self.alpha * np.eye(X.shape[1])
        self.W = np.linalg.solve(A, X.T @ Y)
    def predict(self, data, rel): return self._x(data, rel) @ self.W

class IWWAModel:
    """包裝 IWWA 編碼器。mode: trust_gate / average；present: 可用感官。"""
    def __init__(self, mode="trust_gate", present=None, name=None):
        self.mode = mode; self.present = present
        self.name = name or f"iwwa_{mode}" + ("_vision_only" if present == ["vision"] else "")
    def fit(self, data, rel, seed=0):
        self.model = IWWAEncoder(seed=seed).fit(data, rel, epochs=250, seed=seed)
    def predict(self, data, rel):
        pred, *_ = self.model.predict_masked(strip_tactile(data), rel, "tactile", self.mode, self.present)
        return pred

REFERENCE = {
    "mean_predictor": lambda: MeanPredictor(),
    "ridge_concat": lambda: RidgeConcat(False),
    "ridge_concat_with_rel": lambda: RidgeConcat(True),
    "iwwa_average": lambda: IWWAModel("average"),
    "iwwa_vision_only": lambda: IWWAModel("trust_gate", ["vision"], "iwwa_vision_only"),
    "iwwa_trust_gate": lambda: IWWAModel("trust_gate"),
}

# ---------------- 評估 ----------------
def evaluate_one(model, seed):
    (tr, tr_rel, _), (te, te_rel, te_c), (cal, cal_rel, cal_c) = make_split(seed)
    model.fit(tr, tr_rel, seed=seed)
    p = model.predict(strip_tactile(te), te_rel)
    mse = float(np.mean((p - te["tactile"])**2))
    dark = te_rel["vision"] < 0.5
    mse_dark = float(np.mean((p[dark] - te["tactile"][dark])**2))
    score = contact_score(p)
    pc = model.predict(strip_tactile(cal), cal_rel)
    calib = platt_fit(contact_score(pc), cal_c)
    return {"mse": mse, "mse_dark": mse_dark, "auroc": auroc(score, te_c),
            "ece": ece(calib(score), te_c)}

def evaluate(model_factory, seeds=SEEDS):
    """model_factory: 無參數函式，每次回傳新模型（需有 fit(data, rel, seed) 與 predict(data, rel)）。"""
    runs = [evaluate_one(model_factory(), s) for s in seeds]
    return runs

def summarize(runs):
    out = {}
    for k in ["mse", "mse_dark", "auroc", "ece"]:
        v = np.array([r[k] for r in runs]); out[k] = (float(v.mean()), float(v.std()))
    return out

def paired_ci(a_runs, b_runs, key):
    d = np.array([a[key] - b[key] for a, b in zip(a_runs, b_runs)]); n = len(d)
    h = T975_DF4 * d.std(ddof=1) / math.sqrt(n)
    return float(d.mean()), [float(d.mean() - h), float(d.mean() + h)]

def run_reference():
    results = {}; raw = {}
    for name, factory in REFERENCE.items():
        runs = evaluate(factory)
        raw[name] = runs
        results[name] = {k: {"mean": round(v[0], 4), "std": round(v[1], 4)} for k, v in summarize(runs).items()}
    ref = raw["iwwa_trust_gate"]
    for name in raw:
        if name == "iwwa_trust_gate": continue
        results[name]["paired_vs_iwwa_trust_gate"] = {}
        for k in ["mse", "auroc"]:
            mean, ci = paired_ci(raw[name], ref, k)
            results[name]["paired_vs_iwwa_trust_gate"][k] = {
                "mean_diff(model-iwwa)": round(mean, 4), "ci95": [round(x, 4) for x in ci]}
    return results

def print_table(res):
    print(f"{'model':24s} {'MSE':>16s} {'MSE(dark)':>16s} {'AUROC':>14s} {'ECE':>8s}")
    for n, r in res.items():
        print(f"{n:24s} {r['mse']['mean']:.4f}±{r['mse']['std']:.4f}   {r['mse_dark']['mean']:.4f}±{r['mse_dark']['std']:.4f}   "
              f"{r['auroc']['mean']:.3f}±{r['auroc']['std']:.3f}   {r['ece']['mean']:.3f}")

if __name__ == "__main__":
    res = run_reference()
    print_table(res)
    json.dump(res, open("bench_results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    if "--check" in sys.argv:
        exp = json.load(open("expected_results.json", encoding="utf-8")); bad = []
        for n in exp:
            for k in ["mse", "mse_dark", "auroc", "ece"]:
                if abs(exp[n][k]["mean"] - res[n][k]["mean"]) > 0.002: bad.append((n, k, exp[n][k]["mean"], res[n][k]["mean"]))
        print("CHECK:", "PASS" if not bad else f"FAIL {bad}")
        sys.exit(0 if not bad else 1)
