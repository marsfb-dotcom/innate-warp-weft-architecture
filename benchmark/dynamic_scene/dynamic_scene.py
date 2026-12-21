# IWWA 動態環境實驗（探索性模擬實驗）
# 授權：文件 CC BY-NC 4.0、程式 PolyForm Noncommercial 1.0.0（非商業免費，商業須授權 marsfb@gmail.com）
# 構想與設計：陳彥志 Chen Yen Chih (Taiwan, ROC)｜2026-12-22
# 場景：暗處非全黑＋微光閃爍（視覺可靠度逐刻波動）、干擾物體突發混入視覺
#   （魚/蜂式，動靜不全是目標）、車子經過間歇噪聲（聽覺被蓋數秒後恢復）、
#   環境弱訊號穩定。可靠度逐刻變化且具時間結構（突發有持續時間）是核心。
# 任務：遮觸覺，由視覺/聽覺/環境預測觸覺真值與接觸事件（同 H3 任務定義）。
# 對照：①嶺迴歸＋自估可靠度（含 x*rel 交互，事實上已是逐樣本線性閘門）
#       ②IWWA 編碼器信任閘門（w=rel 正規化）③學習式閘門（小型 MLP，
#         輸入自估可靠度＋品質特徵＋時間特徵，softmax 加權各感官專家）
#       ④最佳單感官（調參種子選）
# 診斷組：專家信任閘門（同專家、手工權重，隔離「編碼器瓶頸」與「閘門公式」）、
#         學習式閘門無時間特徵版（隔離時間結構的價值）。
# 可靠度一律自估（跨感官一致性殘差＋可觀測品質特徵，訓練集擬合），不用先知值；
# 先知值僅用於報告自估 MAE。調參種子 0-2（選單感官基線），測試種子 100-109。
# 重現：python3 dynamic_scene.py
import json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from iwwa_encoder import IWWAEncoder, auroc, platt_fit, ece

MODS = ["vision", "audio", "env"]
T = 60

def markov_bursts(rng, S, p_on, p_off):
    state = np.zeros((S, T), bool); cur = np.zeros(S, bool)
    for t in range(T):
        turn_on = (~cur) & (rng.random(S) < p_on)
        turn_off = cur & (rng.random(S) < p_off)
        cur = (cur | turn_on) & ~turn_off
        state[:, t] = cur
    return state

def vision_feats(L, rng):
    soft, rough, dens, dtemp, size, moist = [L[..., i] for i in range(6)]
    nz = lambda s: rng.normal(0, s, soft.shape)
    return np.stack([soft*.8+nz(.08), rough*.9+nz(.08), (1-dens)*.6+nz(.1), size+nz(.05),
        moist*.7+nz(.09), soft*rough+nz(.1), np.sin(rough*3)+nz(.1), dens*size+nz(.1),
        (1-soft)*.8+nz(.08), moist*size+nz(.1), rough**2+nz(.08), soft**2+nz(.08)], -1)

def audio_feats(L, rng):
    soft, rough, dens, dtemp, size, moist = [L[..., i] for i in range(6)]
    nz = lambda s: rng.normal(0, s, soft.shape)
    return np.stack([dens*1.2-size*.5+nz(.07), (1-soft)*.9+nz(.07), dens*soft+nz(.08),
        size+nz(.06), rough*.5+nz(.08), moist*.4+nz(.08), dens**2+nz(.07), (1-moist)*.6+nz(.08)], -1)

def generate(S, rng):
    """回傳攤平 (S*T) 的 data/rel_true/contact/tactile_true/burst 標記，及串流形狀供時間特徵。"""
    L0 = rng.random((S, 6)); L = np.zeros((S, T, 6)); cur = L0.copy()
    for t in range(T):
        cur = np.clip(.88*cur + .12*L0 + rng.normal(0, .045, (S, 6)), 0, 1)
        L[:, t] = cur
    Ldist = rng.random((S, 1, 6)) * np.ones((1, T, 1))
    # 微光閃爍：基礎微光（非全黑）＋正弦閃爍＋隨機變暗突發
    base = rng.uniform(.22, .55, (S, 1)); amp = rng.uniform(.08, .25, (S, 1))
    freq = rng.uniform(.04, .18, (S, 1)); phase = rng.uniform(0, 6.28, (S, 1))
    tt = np.arange(T)[None, :]
    illum = base + amp*np.sin(6.283*freq*tt + phase)
    dim = markov_bursts(rng, S, .03, .25)
    illum = np.clip(illum - dim*rng.uniform(.15, .4, (S, 1)), .03, .95)
    # 干擾物體突發混入視覺
    dist = markov_bursts(rng, S, .025, .3)
    alpha = dist * rng.uniform(.35, .85, (S, 1))
    vision = vision_feats(L, rng)
    vision = (1-alpha)[..., None]*vision + alpha[..., None]*vision_feats(Ldist, rng)
    vision *= (.45 + .55*illum)[..., None]
    vision += rng.normal(0, 1, vision.shape) * (.04 + .55*(1-illum))[..., None]
    occ = rng.random(vision.shape) < (.3*(1-illum))[..., None]
    vision = np.where(occ, 0.0, vision)
    # 車子經過：間歇噪聲突發（持續數步後恢復）
    car = markov_bursts(rng, S, .018, .18)
    car_level = car * rng.uniform(.6, 1.0, (S, 1))
    bg = rng.uniform(0, .25, (S, 1))
    audio = audio_feats(L, rng)
    audio += rng.normal(0, 1, audio.shape) * (.04 + .75*car_level + .3*bg)[..., None]
    # 環境弱訊號（穩定）
    soft, rough, dens, dtemp, size, moist = [L[..., i] for i in range(6)]
    nz = lambda s: rng.normal(0, s, soft.shape)
    env = np.stack([dtemp*.6+nz(.1), moist*.8+nz(.1), size*.3+nz(.12),
                    soft*.2+nz(.12), rough*.2+nz(.12), dens*.3+nz(.12)], -1)
    tactile_true = np.stack([soft+nz(.05), rough+nz(.05), dens*.8+nz(.06), dtemp+nz(.05),
        moist*.9+nz(.06), soft*moist+nz(.07), rough*soft+nz(.07), size*.7+nz(.06),
        (1-soft)*dens+nz(.07), np.cos(rough*2)+nz(.08)], -1)
    tactile_obs = tactile_true + rng.normal(0, .03, tactile_true.shape)
    logit = 3*soft + 3*moist - 2.5*rough - 1.8
    contact = (rng.random((S, T)) < 1/(1+np.exp(-logit))).astype(int)
    rel_true = {"vision": np.clip(illum - .65*alpha, .03, 1),
                "audio": np.clip(1 - .85*car_level - .25*bg, .03, 1),
                "env": np.full((S, T), .7),
                "tactile": np.full((S, T), .95)}
    burst = (car | dist | (illum < .3))
    flat = lambda a: a.reshape(S*T, -1) if a.ndim == 3 else a.reshape(S*T)
    data = {"vision": flat(vision), "audio": flat(audio), "env": flat(env),
            "tactile": flat(tactile_obs)}
    return {"data": data, "rel_true": {m: flat(v) for m, v in rel_true.items()},
            "contact": flat(contact), "tactile_true": flat(tactile_true),
            "burst": flat(burst), "S": S}

# ---------- 可靠度自估：跨感官一致性殘差＋可觀測品質特徵 ----------
def ridge_fit(X, Y, alpha=10.0):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    return np.linalg.solve(Xb.T@Xb + alpha*np.eye(Xb.shape[1]), Xb.T@Y)
def ridge_pred(W, X): return np.hstack([X, np.ones((len(X), 1))]) @ W

def quality_feats(data, S):
    """僅用可觀測訊號：能量、離散度、近零比例、逐刻變化量（串流內）。"""
    out = {}
    for m in MODS:
        x = data[m].reshape(S, T, -1)
        diff = np.zeros_like(x); diff[:, 1:] = x[:, 1:] - x[:, :-1]
        f = np.stack([np.abs(x).mean(-1), x.std(-1), (np.abs(x) < .02).mean(-1),
                      np.abs(diff).mean(-1)], -1)
        out[m] = f.reshape(S*T, -1)
    return out

class RelSelfEst:
    def fit(self, ds):
        data, S = ds["data"], ds["S"]
        self.cross, self.reg = {}, {}
        q = quality_feats(data, S)
        for m in MODS:
            others = np.hstack([data[o] for o in MODS if o != m])
            self.cross[m] = ridge_fit(others, data[m])
            resid = np.mean((data[m] - ridge_pred(self.cross[m], others))**2, 1)
            X = np.hstack([np.log(resid + 1e-6)[:, None], q[m]])
            self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
            self.reg[m] = (ridge_fit((X-self.mu)/self.sd, ds["rel_true"][m][:, None], 1.0),
                           self.mu, self.sd)
        return self
    def estimate(self, ds):
        data, S = ds["data"], ds["S"]; q = quality_feats(data, S); rel = {}
        for m in MODS:
            others = np.hstack([data[o] for o in MODS if o != m])
            resid = np.mean((data[m] - ridge_pred(self.cross[m], others))**2, 1)
            X = np.hstack([np.log(resid + 1e-6)[:, None], q[m]])
            W, mu, sd = self.reg[m]
            rel[m] = np.clip(ridge_pred(W, (X-mu)/sd)[:, 0], .03, 1)
        rel["tactile"] = np.full(len(data["env"]), .95)
        return rel

def temporal_feats(rel, S):
    """自估可靠度的時間特徵：前一刻、變化量、近 5 步平均（串流內，不跨串流）。"""
    parts = []
    for m in MODS:
        r = rel[m].reshape(S, T)
        lag = np.hstack([r[:, :1], r[:, :-1]])
        roll = np.stack([r[:, max(0, t-4):t+1].mean(1) for t in range(T)], 1)
        parts += [lag.reshape(-1, 1), (r-lag).reshape(-1, 1), roll.reshape(-1, 1)]
    return np.hstack(parts)

# ---------- 學習式閘門（小型 MLP，softmax 加權專家） ----------
class LearnedGate:
    def __init__(self, d_in, hidden=32, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, math.sqrt(2/d_in), (d_in, hidden)); self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, math.sqrt(2/hidden), (hidden, 3)); self.b2 = np.zeros(3)
    def weights(self, X):
        h = np.tanh(X @ self.W1 + self.b1)
        z = h @ self.W2 + self.b2; z -= z.max(1, keepdims=True)
        e = np.exp(z); return e / e.sum(1, keepdims=True)
    def fit(self, X, P, Y, epochs=40, lr=.01, seed=0):
        """P: (n,3,10) 各專家預測；Y: (n,10) 觀測觸覺。Adam。"""
        rng = np.random.default_rng(seed); n = len(X)
        params = [self.W1, self.b1, self.W2, self.b2]
        mt = [np.zeros_like(p) for p in params]; vt = [np.zeros_like(p) for p in params]
        step = 0
        for ep in range(epochs):
            idx = rng.permutation(n)
            for s in range(0, n, 512):
                b = idx[s:s+512]; Xb, Pb, Yb = X[b], P[b], Y[b]
                h = np.tanh(Xb @ self.W1 + self.b1)
                z = h @ self.W2 + self.b2; z -= z.max(1, keepdims=True)
                e = np.exp(z); w = e / e.sum(1, keepdims=True)          # (b,3)
                pred = np.einsum("bi,bid->bd", w, Pb)
                dpred = 2*(pred-Yb)/ (len(b)*Y.shape[1])
                dw = np.einsum("bd,bid->bi", dpred, Pb)
                dz = w * (dw - (dw*w).sum(1, keepdims=True))
                dh = (dz @ self.W2.T) * (1-h**2)
                grads = [Xb.T@dh, dh.sum(0), h.T@dz, dz.sum(0)]
                step += 1
                for i, p in enumerate(params):
                    mt[i] = .9*mt[i] + .1*grads[i]; vt[i] = .999*vt[i] + .001*grads[i]**2
                    p -= lr * (mt[i]/(1-.9**step)) / (np.sqrt(vt[i]/(1-.999**step)) + 1e-8)
        return self

class LearnedGatePerDim:
    """逐維度學習式閘門：每個觸覺維度各自決定信哪個感官（感官內部多維表徵）。"""
    def __init__(self, d_in, hidden=32, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, math.sqrt(2/d_in), (d_in, hidden)); self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, math.sqrt(2/hidden), (hidden, 30)); self.b2 = np.zeros(30)
    def weights(self, X):
        h = np.tanh(X @ self.W1 + self.b1)
        z = (h @ self.W2 + self.b2).reshape(-1, 3, 10); z -= z.max(1, keepdims=True)
        e = np.exp(z); return e / e.sum(1, keepdims=True)
    def fit(self, X, P, Y, epochs=40, lr=.01, seed=0):
        rng = np.random.default_rng(seed); n = len(X)
        params = [self.W1, self.b1, self.W2, self.b2]
        mt = [np.zeros_like(p) for p in params]; vt = [np.zeros_like(p) for p in params]
        step = 0
        for ep in range(epochs):
            idx = rng.permutation(n)
            for s in range(0, n, 512):
                b = idx[s:s+512]; Xb, Pb, Yb = X[b], P[b], Y[b]
                h = np.tanh(Xb @ self.W1 + self.b1)
                z = (h @ self.W2 + self.b2).reshape(-1, 3, 10); z -= z.max(1, keepdims=True)
                e = np.exp(z); w = e / e.sum(1, keepdims=True)
                pred = np.einsum("bid,bid->bd", w, Pb)
                dpred = 2*(pred-Yb)/(len(b)*Y.shape[1])
                dw = dpred[:, None, :] * Pb
                dz = w * (dw - (dw*w).sum(1, keepdims=True))
                dz2 = dz.reshape(len(b), 30)
                dh = (dz2 @ self.W2.T) * (1-h**2)
                grads = [Xb.T@dh, dh.sum(0), h.T@dz2, dz2.sum(0)]
                step += 1
                for i, p in enumerate(params):
                    mt[i] = .9*mt[i] + .1*grads[i]; vt[i] = .999*vt[i] + .001*grads[i]**2
                    p -= lr * (mt[i]/(1-.9**step)) / (np.sqrt(vt[i]/(1-.999**step)) + 1e-8)
        return self

def contact_score(p): return p[:, 0] + p[:, 4] - p[:, 1]

def eval_pred(p, pc, ds, cal):
    calib = platt_fit(contact_score(pc), cal["contact"])
    burst = ds["burst"]
    return {"auroc": auroc(contact_score(p), ds["contact"]),
            "ece": ece(calib(contact_score(p)), ds["contact"]),
            "mse": float(np.mean((p-ds["tactile_true"])**2)),
            "auroc_burst": auroc(contact_score(p)[burst], ds["contact"][burst]),
            "mse_burst": float(np.mean((p[burst]-ds["tactile_true"][burst])**2)),
            "mse_calm": float(np.mean((p[~burst]-ds["tactile_true"][~burst])**2))}

def run_seed(seed, epochs_enc=120):
    rng = np.random.default_rng(seed)
    tr, te, cal = generate(200, rng), generate(100, rng), generate(50, rng)
    est = RelSelfEst().fit(tr)
    rel = {k: est.estimate(v) for k, v in [("tr", tr), ("te", te), ("cal", cal)]}
    out = {"rel_mae": {m: float(np.abs(rel["te"][m]-te["rel_true"][m]).mean()) for m in MODS},
           "burst_rate": float(te["burst"].mean())}
    # 各感官專家（嶺迴歸）
    experts = {m: ridge_fit(tr["data"][m], tr["data"]["tactile"], 1.0) for m in MODS}
    P = {k: np.stack([ridge_pred(experts[m], ds["data"][m]) for m in MODS], 1)
         for k, ds in [("tr", tr), ("te", te), ("cal", cal)]}
    for i, m in enumerate(MODS):
        out[f"single_{m}"] = eval_pred(P["te"][:, i], P["cal"][:, i], te, cal)
    # ① 嶺迴歸＋自估可靠度（含 x*rel 交互）
    def ridge_x(ds, r):
        parts = []
        for m in MODS: parts += [ds["data"][m], ds["data"][m]*r[m][:, None]]
        parts.append(np.column_stack([r[m] for m in MODS]))
        return np.hstack(parts)
    Wr = ridge_fit(ridge_x(tr, rel["tr"]), tr["data"]["tactile"], 1.0)
    out["ridge_rel"] = eval_pred(ridge_pred(Wr, ridge_x(te, rel["te"])),
                                 ridge_pred(Wr, ridge_x(cal, rel["cal"])), te, cal)
    # 診斷：專家信任閘門（手工 w∝rel）
    def trust_w(r):
        W = np.column_stack([r[m] for m in MODS]); return W / W.sum(1, keepdims=True)
    out["expert_trust_gate"] = eval_pred(
        np.einsum("bi,bid->bd", trust_w(rel["te"]), P["te"]),
        np.einsum("bi,bid->bd", trust_w(rel["cal"]), P["cal"]), te, cal)
    # ③ 學習式閘門（全特徵／無時間特徵）
    def gate_X(ds, r, temporal=True):
        q = quality_feats(ds["data"], ds["S"])
        parts = [np.column_stack([r[m] for m in MODS])] + [q[m] for m in MODS]
        if temporal: parts.append(temporal_feats(r, ds["S"]))
        return np.hstack(parts)
    for name, temporal in [("learned_gate", True), ("learned_gate_notemporal", False)]:
        Xtr, Xte, Xcal = gate_X(tr, rel["tr"], temporal), gate_X(te, rel["te"], temporal), gate_X(cal, rel["cal"], temporal)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        gate = LearnedGate(Xtr.shape[1], seed=seed).fit(
            (Xtr-mu)/sd, P["tr"], tr["data"]["tactile"], seed=seed)
        out[name] = eval_pred(np.einsum("bi,bid->bd", gate.weights((Xte-mu)/sd), P["te"]),
                              np.einsum("bi,bid->bd", gate.weights((Xcal-mu)/sd), P["cal"]), te, cal)
        if temporal:
            out["learned_gate_weights_burst"] = {
                m: float(gate.weights((Xte-mu)/sd)[te["burst"], i].mean()) for i, m in enumerate(MODS)}
    Xtr, Xte, Xcal = gate_X(tr, rel["tr"], True), gate_X(te, rel["te"], True), gate_X(cal, rel["cal"], True)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    gate_pd = LearnedGatePerDim(Xtr.shape[1], seed=seed).fit((Xtr-mu)/sd, P["tr"], tr["data"]["tactile"], seed=seed)
    out["learned_gate_perdim"] = eval_pred(
        np.einsum("bid,bid->bd", gate_pd.weights((Xte-mu)/sd), P["te"]),
        np.einsum("bid,bid->bd", gate_pd.weights((Xcal-mu)/sd), P["cal"]), te, cal)
    # ② IWWA 編碼器信任閘門
    model = IWWAEncoder(seed=seed).fit(tr["data"], rel["tr"], epochs=epochs_enc, seed=seed)
    strip = lambda ds: {**ds["data"], "tactile": np.zeros_like(ds["data"]["tactile"])}
    p, *_ = model.predict_masked(strip(te), rel["te"], "tactile", "trust_gate")
    pc, *_ = model.predict_masked(strip(cal), rel["cal"], "tactile", "trust_gate")
    out["iwwa_encoder_trust_gate"] = eval_pred(p, pc, te, cal)
    return out

def paired_ci(diffs):
    d = np.array(diffs); n = len(d)
    t = {2: 4.303, 9: 2.262}.get(n-1, 1.96)
    h = t * d.std(ddof=1) / math.sqrt(n)
    return {"mean": round(float(d.mean()), 4),
            "ci95": [round(float(d.mean()-h), 4), round(float(d.mean()+h), 4)]}

if __name__ == "__main__":
    t0 = time.time()
    tune = [run_seed(s) for s in [0, 1, 2]]
    singles = [f"single_{m}" for m in MODS]
    best_single = max(singles, key=lambda m: np.mean([r[m]["auroc"] for r in tune]))
    print("調參最佳單感官:", best_single, f"({time.time()-t0:.0f}s)", flush=True)
    test = []
    for s in range(100, 110):
        test.append(run_seed(s)); print(f"seed {s} done ({time.time()-t0:.0f}s)", flush=True)
    names = [k for k in test[0] if isinstance(test[0][k], dict) and "auroc" in test[0][k]]
    summary = {name: {k: {"mean": round(float(np.mean([r[name][k] for r in test])), 4),
                          "std": round(float(np.std([r[name][k] for r in test])), 4)}
                      for k in test[0][name]} for name in names}
    summary["rel_mae"] = {m: round(float(np.mean([r["rel_mae"][m] for r in test])), 4) for m in MODS}
    summary["burst_rate"] = round(float(np.mean([r["burst_rate"] for r in test])), 4)
    summary["best_single"] = best_single
    pairs = {}
    for name in names:
        if name == "ridge_rel": continue
        pairs[f"{name}_minus_ridge_auroc"] = paired_ci(
            [r[name]["auroc"]-r["ridge_rel"]["auroc"] for r in test])
        pairs[f"ridge_minus_{name}_mse"] = paired_ci(
            [r["ridge_rel"]["mse"]-r[name]["mse"] for r in test])
        pairs[f"{name}_minus_ridge_auroc_burst"] = paired_ci(
            [r[name]["auroc_burst"]-r["ridge_rel"]["auroc_burst"] for r in test])
    print(json.dumps({"summary": summary, "paired": pairs}, ensure_ascii=False, indent=2))
    json.dump({"best_single": best_single, "test_seeds": list(range(100, 110)),
               "summary": summary, "paired": pairs, "runs": test, "tune_runs": tune},
              open("dynamic_scene_results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
