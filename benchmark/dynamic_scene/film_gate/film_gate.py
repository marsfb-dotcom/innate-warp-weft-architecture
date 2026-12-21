# IWWA 閘門改版實驗：FiLM 特徵層閘門（探索性模擬實驗）
# 授權：文件 CC BY-NC 4.0、程式 PolyForm Noncommercial 1.0.0（非商業免費，商業須授權 marsfb@gmail.com）
# 構想與設計：陳彥志 Chen Yen Chih (Taiwan, ROC)｜2026-12-22
# 改版：閘門由專家輸出加權搬到特徵層——可靠度/情境（自估可靠度＋可觀測品質特徵，
#   不含被遮觸覺、不含接觸標籤、不含先知可靠度）經條件器輸出逐感官、逐特徵的
#   gamma/beta，調制各感官編碼器特徵（FiLM 式），端到端以觸覺預測任務訓練。
#   gamma=tanh(raw) 使縮放 (1+gamma) 落在 [0,2]、beta=0.5*tanh(raw) 有界，
#   權重可讀；來源標示與可靠度報告留在約束/報告層，不綁融合公式。
# 對照：嶺迴歸＋自估可靠度、舊手工閘門（IWWA 編碼器信任閘門 w∝rel）、
#   逐維度學習閘門、聯合 MLP、新 FiLM 閘門；消融：FiLM 無情境（gamma=beta=0）、
#   FiLM 僅可靠度情境。
# 種子分離：調參種子 0-2 選 FiLM 架構/超參，凍結後測試種子 100-109 配對比較。
# 場景與任務沿用 ../dynamic_scene.py，不調場景、不改門檻。
# 重現：python3 film_gate.py（numpy only）
import json, math, os, sys, time
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
import dynamic_scene as D
from diag_affine import JointMLP

MODS = D.MODS  # vision, audio, env

# ---------------- 資料準備（沿用 dynamic_scene 場景） ----------------
def prep(seed):
    rng = np.random.default_rng(seed)
    tr, te, cal = D.generate(200, rng), D.generate(100, rng), D.generate(50, rng)
    est = D.RelSelfEst().fit(tr)
    rel = {k: est.estimate(v) for k, v in [("tr", tr), ("te", te), ("cal", cal)]}
    return tr, te, cal, rel

def context_X(ds, r, mode="rel_quality"):
    if mode == "rel_only":
        return np.column_stack([r[m] for m in MODS])
    q = D.quality_feats(ds["data"], ds["S"])
    return np.hstack([np.column_stack([r[m] for m in MODS])] + [q[m] for m in MODS])

def gate_X(ds, r):
    q = D.quality_feats(ds["data"], ds["S"])
    return np.hstack([np.column_stack([r[m] for m in MODS])]
                     + [q[m] for m in MODS] + [D.temporal_feats(r, ds["S"])])

def joint_X(ds, r):
    parts = []
    for m in MODS:
        parts += [ds["data"][m], ds["data"][m] * r[m][:, None]]
    parts.append(np.column_stack([r[m] for m in MODS]))
    return np.hstack(parts)

# ---------------- FiLM 特徵層閘門（numpy 手寫反向傳播） ----------------
class FiLMGate:
    def __init__(self, d_mods, d_ctx, H=16, cond_hidden=24, head_hidden=48, seed=0):
        rng = np.random.default_rng(seed)
        self.H = H
        self.We = [rng.normal(0, math.sqrt(2 / d), (d, H)) for d in d_mods]
        self.be = [np.zeros(H) for _ in d_mods]
        self.Wc1 = rng.normal(0, math.sqrt(2 / d_ctx), (d_ctx, cond_hidden))
        self.bc1 = np.zeros(cond_hidden)
        # 條件器輸出小初始化：起始近恆等調制（gamma≈0, beta≈0）
        self.Wc2 = rng.normal(0, 0.01, (cond_hidden, 3 * 2 * H))
        self.bc2 = np.zeros(3 * 2 * H)
        self.Wh1 = rng.normal(0, math.sqrt(2 / (3 * H)), (3 * H, head_hidden))
        self.bh1 = np.zeros(head_hidden)
        self.Wh2 = rng.normal(0, math.sqrt(2 / head_hidden), (head_hidden, 10))
        self.bh2 = np.zeros(10)

    def params(self):
        return self.We + self.be + [self.Wc1, self.bc1, self.Wc2, self.bc2,
                                    self.Wh1, self.bh1, self.Wh2, self.bh2]

    def n_params(self):
        return int(sum(p.size for p in self.params()))

    def forward(self, Xs, C, use_context=True):
        a = [np.tanh(Xs[i] @ self.We[i] + self.be[i]) for i in range(3)]
        if use_context:
            hc = np.tanh(C @ self.Wc1 + self.bc1)
            raw = (hc @ self.Wc2 + self.bc2).reshape(-1, 3, 2, self.H)
            gamma = np.tanh(raw[:, :, 0])
            beta = 0.5 * np.tanh(raw[:, :, 1])
        else:
            hc = None
            gamma = np.zeros((len(C), 3, self.H))
            beta = np.zeros((len(C), 3, self.H))
        mod = [(1 + gamma[:, i]) * a[i] + beta[:, i] for i in range(3)]
        z = np.hstack(mod)
        hh = np.tanh(z @ self.Wh1 + self.bh1)
        pred = hh @ self.Wh2 + self.bh2
        cache = (a, hc, gamma, beta, z, hh)
        return pred, cache

    def loss_grads(self, Xs, C, Y, wd=1e-4, use_context=True):
        b = len(Y)
        pred, (a, hc, gamma, beta, z, hh) = self.forward(Xs, C, use_context)
        loss = float(np.mean((pred - Y) ** 2))
        dpred = 2 * (pred - Y) / (b * Y.shape[1])
        dWh2 = hh.T @ dpred + wd * self.Wh2; dbh2 = dpred.sum(0)
        dhh = (dpred @ self.Wh2.T) * (1 - hh ** 2)
        dWh1 = z.T @ dhh + wd * self.Wh1; dbh1 = dhh.sum(0)
        dz = (dhh @ self.Wh1.T).reshape(b, 3, self.H)
        dWe, dbe = [], []
        dgamma = np.zeros_like(gamma); dbeta = np.zeros_like(beta)
        for i in range(3):
            dmod = dz[:, i]
            dgamma[:, i] = dmod * a[i]
            dbeta[:, i] = dmod
            da = dmod * (1 + gamma[:, i])
            dpre = da * (1 - a[i] ** 2)
            dWe.append(Xs[i].T @ dpre + wd * self.We[i]); dbe.append(dpre.sum(0))
        if use_context:
            draw = np.zeros((b, 3, 2, self.H))
            draw[:, :, 0] = dgamma * (1 - gamma ** 2)
            draw[:, :, 1] = dbeta * 0.5 * (1 - (2 * beta) ** 2)
            drawf = draw.reshape(b, -1)
            dWc2 = hc.T @ drawf + wd * self.Wc2; dbc2 = drawf.sum(0)
            dhc = (drawf @ self.Wc2.T) * (1 - hc ** 2)
            dWc1 = C.T @ dhc + wd * self.Wc1; dbc1 = dhc.sum(0)
        else:
            dWc1 = np.zeros_like(self.Wc1); dbc1 = np.zeros_like(self.bc1)
            dWc2 = np.zeros_like(self.Wc2); dbc2 = np.zeros_like(self.bc2)
        grads = dWe + dbe + [dWc1, dbc1, dWc2, dbc2, dWh1, dbh1, dWh2, dbh2]
        return loss, grads

    def fit(self, Xs, C, Y, epochs=60, lr=0.005, wd=1e-4, seed=0, use_context=True):
        rng = np.random.default_rng(seed); n = len(Y)
        params = self.params()
        mt = [np.zeros_like(p) for p in params]; vt = [np.zeros_like(p) for p in params]
        step = 0
        for ep in range(epochs):
            idx = rng.permutation(n)
            for s in range(0, n, 512):
                bidx = idx[s:s + 512]
                _, grads = self.loss_grads([X[bidx] for X in Xs], C[bidx], Y[bidx],
                                           wd=wd, use_context=use_context)
                step += 1
                for i, p in enumerate(params):
                    mt[i] = .9 * mt[i] + .1 * grads[i]
                    vt[i] = .999 * vt[i] + .001 * grads[i] ** 2
                    p -= lr * (mt[i] / (1 - .9 ** step)) / (np.sqrt(vt[i] / (1 - .999 ** step)) + 1e-8)
        return self

    def predict(self, Xs, C, use_context=True):
        return self.forward(Xs, C, use_context)[0]

    def gamma_beta(self, C):
        hc = np.tanh(C @ self.Wc1 + self.bc1)
        raw = (hc @ self.Wc2 + self.bc2).reshape(-1, 3, 2, self.H)
        return np.tanh(raw[:, :, 0]), 0.5 * np.tanh(raw[:, :, 1])

class FiLMWrapper:
    """標準化封裝：各感官特徵與情境以訓練集統計標準化。"""
    def __init__(self, cfg, ctx_mode="rel_quality", use_context=True):
        self.cfg, self.ctx_mode, self.use_context = cfg, ctx_mode, use_context
    def _Xs(self, ds):
        return [(ds["data"][m] - self.mu[i]) / self.sd[i] for i, m in enumerate(MODS)]
    def _C(self, ds, r):
        return (context_X(ds, r, self.ctx_mode) - self.cmu) / self.csd
    def fit(self, tr, rel_tr, seed):
        self.mu = [tr["data"][m].mean(0) for m in MODS]
        self.sd = [tr["data"][m].std(0) + 1e-9 for m in MODS]
        C = context_X(tr, rel_tr, self.ctx_mode)
        self.cmu, self.csd = C.mean(0), C.std(0) + 1e-9
        self.model = FiLMGate([tr["data"][m].shape[1] for m in MODS], C.shape[1],
                              H=self.cfg["H"], cond_hidden=self.cfg["cond"],
                              head_hidden=self.cfg["head"], seed=seed)
        self.model.fit(self._Xs(tr), self._C(tr, rel_tr), tr["data"]["tactile"],
                       epochs=self.cfg["epochs"], lr=self.cfg["lr"], wd=self.cfg["wd"],
                       seed=seed, use_context=self.use_context)
        return self
    def predict(self, ds, r):
        return self.model.predict(self._Xs(ds), self._C(ds, r), self.use_context)

# ---------------- 梯度檢查 ----------------
def gradcheck():
    rng = np.random.default_rng(0)
    d_mods = [12, 8, 6]; H = 4
    net = FiLMGate(d_mods, 15, H=H, cond_hidden=6, head_hidden=8, seed=1)
    Xs = [rng.normal(size=(7, d)) for d in d_mods]
    C = rng.normal(size=(7, 15)); Y = rng.normal(size=(7, 10))
    wd = 1e-4
    def loss_only():
        pred, _ = net.forward(Xs, C, True)
        reg = wd * sum(float((p ** 2).sum()) for p in
                       net.We + [net.Wc1, net.Wc2, net.Wh1, net.Wh2]) / 2
        # loss_grads 的 wd 項梯度為 wd*W，對應損失 (wd/2)||W||^2
        return float(np.mean((pred - Y) ** 2)) + reg
    _, grads = net.loss_grads(Xs, C, Y, wd=wd, use_context=True)
    params = net.params()
    eps = 1e-6; worst = 0.0
    for pi, p in enumerate(params):
        for _ in range(3):
            idx = tuple(rng.integers(0, s) for s in p.shape)
            orig = p[idx]
            p[idx] = orig + eps; lp = loss_only()
            p[idx] = orig - eps; lm = loss_only()
            p[idx] = orig
            num = (lp - lm) / (2 * eps)
            worst = max(worst, abs(num - grads[pi][idx]) / (abs(num) + abs(grads[pi][idx]) + 1e-9))
    return worst

# ---------------- 調參（種子 0-2） ----------------
CONFIGS = {
    "A_H16_c24_h48_e60":  dict(H=16, cond=24, head=48, epochs=60,  lr=0.005, wd=1e-4),
    "B_H24_c32_h64_e60":  dict(H=24, cond=32, head=64, epochs=60,  lr=0.005, wd=1e-4),
    "C_H16_c24_h48_e100": dict(H=16, cond=24, head=48, epochs=100, lr=0.003, wd=1e-4),
    "D_H12_c16_h40_e60":  dict(H=12, cond=16, head=40, epochs=60,  lr=0.005, wd=1e-4),
}

def tune():
    rows = {name: [] for name in CONFIGS}
    for seed in [0, 1, 2]:
        tr, te, cal, rel = prep(seed)
        for name, cfg in CONFIGS.items():
            w = FiLMWrapper(cfg).fit(tr, rel["tr"], seed)
            rows[name].append(D.eval_pred(w.predict(te, rel["te"]),
                                          w.predict(cal, rel["cal"]), te, cal))
        print(f"tune seed {seed} done", flush=True)
    summary = {}
    for name, rs in rows.items():
        summary[name] = {k: round(float(np.mean([r[k] for r in rs])), 4)
                         for k in ["auroc", "auroc_burst", "mse", "mse_burst"]}
    best = max(summary, key=lambda n: (summary[n]["auroc"], -summary[n]["mse"]))
    return best, summary

# ---------------- 測試（種子 100-109，配對） ----------------
def load_baselines():
    """對照組沿用先前同場景、同種子、同資料管線的既有結果（已驗證 ridge 逐種子完全一致）。"""
    dyn = json.load(open(os.path.join(HERE, "..", "dynamic_scene_results.json"), encoding="utf-8"))
    diag = json.load(open(os.path.join(HERE, "..", "diag_affine_results.json"), encoding="utf-8"))
    base = []
    for r, s in zip(dyn["runs"], diag):
        assert abs(r["ridge_rel"]["auroc"] - s["ridge_rel"]["auroc"]) < 1e-12
        base.append({"ridge_rel": r["ridge_rel"], "joint_mlp": s["joint_mlp"],
                     "learned_gate_perdim": r["learned_gate_perdim"],
                     "iwwa_encoder_trust_gate": r["iwwa_encoder_trust_gate"],
                     "rel_mae": r["rel_mae"], "burst_rate": r["burst_rate"]})
    return base

def run_test_seed(seed, cfg, base):
    tr, te, cal, rel = prep(seed)
    out = dict(base)
    for name, kw in [("film_gate", {}),
                     ("film_no_context", dict(use_context=False)),
                     ("film_rel_only", dict(ctx_mode="rel_only"))]:
        w = FiLMWrapper(cfg, **kw).fit(tr, rel["tr"], seed)
        out[name] = D.eval_pred(w.predict(te, rel["te"]), w.predict(cal, rel["cal"]), te, cal)
        if name == "film_gate":
            out["film_params"] = w.model.n_params()
            gamma, beta = w.model.gamma_beta(w._C(te, rel["te"]))
            burst = te["burst"]
            out["film_gamma"] = {
                "abs_mean": {m: float(np.abs(gamma[:, i]).mean()) for i, m in enumerate(MODS)},
                "scale_mean_burst": {m: float((1 + gamma[burst, i]).mean()) for i, m in enumerate(MODS)},
                "scale_mean_calm": {m: float((1 + gamma[~burst, i]).mean()) for i, m in enumerate(MODS)},
                "beta_abs_mean": {m: float(np.abs(beta[:, i]).mean()) for i, m in enumerate(MODS)},
            }
    # joint MLP 參數量（55 輸入、hidden 64、10 輸出，沿用 diag_affine 設定）
    out["joint_mlp_params"] = 55 * 64 + 64 + 64 * 10 + 10
    return out

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=10, help="本次最多跑幾個測試種子（checkpoint 續跑）")
    args = ap.parse_args()
    t0 = time.time()
    ckpt_path = os.path.join(HERE, "film_checkpoint.json")
    ckpt = json.load(open(ckpt_path, encoding="utf-8")) if os.path.exists(ckpt_path) else {}
    if "tune_summary" not in ckpt:
        worst = gradcheck()
        print(f"gradcheck worst rel err: {worst:.2e}", flush=True)
        assert worst < 1e-4, "梯度檢查未通過"
        best, tune_summary = tune()
        ckpt.update({"gradcheck_worst_rel_err": worst, "tune_summary": tune_summary,
                     "chosen_config": best, "test": {}})
        json.dump(ckpt, open(ckpt_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    best, tune_summary = ckpt["chosen_config"], ckpt["tune_summary"]
    print("tune:", json.dumps(tune_summary, ensure_ascii=False), "best:", best, flush=True)
    cfg = CONFIGS[best]
    baselines = load_baselines()
    done = 0
    for s in range(100, 110):
        if str(s) in ckpt["test"]:
            continue
        if done >= args.chunk:
            break
        ckpt["test"][str(s)] = run_test_seed(s, cfg, baselines[s - 100])
        json.dump(ckpt, open(ckpt_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        done += 1
        print(f"test seed {s} done ({time.time()-t0:.0f}s)", flush=True)
    if len(ckpt["test"]) < 10:
        print(f"checkpoint {len(ckpt['test'])}/10，續跑請再執行", flush=True)
        sys.exit(0)
    test = [ckpt["test"][str(s)] for s in range(100, 110)]
    names = [k for k in test[0] if isinstance(test[0][k], dict) and "auroc" in test[0][k]]
    summary = {name: {k: {"mean": round(float(np.mean([r[name][k] for r in test])), 4),
                          "std": round(float(np.std([r[name][k] for r in test])), 4)}
                      for k in test[0][name]} for name in names}
    summary["rel_mae"] = {m: round(float(np.mean([r["rel_mae"][m] for r in test])), 4) for m in MODS}
    summary["burst_rate"] = round(float(np.mean([r["burst_rate"] for r in test])), 4)
    summary["film_params"] = int(np.mean([r["film_params"] for r in test]))
    summary["joint_mlp_params"] = int(np.mean([r["joint_mlp_params"] for r in test]))
    summary["film_gamma"] = {
        grp: {m: round(float(np.mean([r["film_gamma"][grp][m] for r in test])), 4) for m in MODS}
        for grp in test[0]["film_gamma"]}
    pairs = {}
    for name in names:
        if name == "ridge_rel":
            continue
        pairs[f"{name}_minus_ridge_auroc"] = D.paired_ci(
            [r[name]["auroc"] - r["ridge_rel"]["auroc"] for r in test])
        pairs[f"{name}_minus_ridge_auroc_burst"] = D.paired_ci(
            [r[name]["auroc_burst"] - r["ridge_rel"]["auroc_burst"] for r in test])
        pairs[f"ridge_minus_{name}_mse"] = D.paired_ci(
            [r["ridge_rel"]["mse"] - r[name]["mse"] for r in test])
    for other in ["joint_mlp", "learned_gate_perdim", "iwwa_encoder_trust_gate",
                  "film_no_context", "film_rel_only"]:
        pairs[f"film_gate_minus_{other}_auroc"] = D.paired_ci(
            [r["film_gate"]["auroc"] - r[other]["auroc"] for r in test])
        pairs[f"film_gate_minus_{other}_auroc_burst"] = D.paired_ci(
            [r["film_gate"]["auroc_burst"] - r[other]["auroc_burst"] for r in test])
    result = {"gradcheck_worst_rel_err": ckpt.get("gradcheck_worst_rel_err"),
              "tune_summary": tune_summary, "chosen_config": best, "config": cfg,
              "test_seeds": list(range(100, 110)), "summary": summary,
              "paired": pairs, "runs": test,
              "baselines_source": "../dynamic_scene_results.json + ../diag_affine_results.json（同場景同種子，ridge 逐種子一致已驗證）"}
    print(json.dumps({k: result[k] for k in
                      ["chosen_config", "summary", "paired"]}, ensure_ascii=False, indent=2))
    json.dump(result, open(os.path.join(HERE, "film_gate_results.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"total {time.time()-t0:.0f}s")
