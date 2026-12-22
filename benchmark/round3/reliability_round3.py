# IWWA 1.5 第三輪 P0-2：可靠度自估升級實驗（五種壓力場景）
# 構想與設計：陳彥志 Chen Yen Chih (Taiwan, ROC)｜2026-12-22
# 授權：PolyForm Noncommercial License 1.0.0（非商業免費，商業須授權 marsfb@gmail.com）
# Required Notice: Copyright (c) 2026 Chen Yen Chih (Taiwan, ROC) (陳彥志).
#
# 問題：可靠度自估在更難的條件下是否還成立——多感官同時失效、相關故障、
#       合理不一致（環境真變、無故障）、未知故障、無乾淨參照？
# 方法對照（差異定義，防換名）：
#   fixed       固定可靠度 0.7（不看訊號）
#   ridge       嶺迴歸、僅品質特徵（訊號統計），點估計
#   consistency 僅跨感官一致性殘差公式 rel=1/(1+resid/c)，點估計
#   mlp         手寫 numpy 小 MLP，品質＋一致性特徵，點估計（無校準、無自適應區間）
#   iwwa        品質＋一致性嶺迴歸 ＋ 分箱校準映射 ＋ 異質不確定性區間
#               （第二個嶺迴歸由特徵預測 |誤差|，區間寬度隨樣本變化，
#                倍率在驗證集上以共形分位數定到 90% 覆蓋）
#   消融：iwwa_no_consistency（去一致性殘差）、iwwa_no_quality（去品質特徵），
#         其餘校準／區間機制相同。
# 非 IWWA 方法的區間一律用驗證集全域 90% 誤差分位數（固定寬度），作為對照。
# 訓練只用已知故障（clean+noise，各感官獨立）；五種測試場景不進訓練／校準。
# 真實可靠度 rel=1/(1+MSE_distortion/0.1)，僅供監督與評分，推論時看不到。
# 誠實聲明：模擬資料、探索性；監督式訓練（用了故障標籤）；不代表真實感測器性能，
#           數字照實，輸了照寫，不調場景刷數字。
# 重現：python3 reliability_round3.py（numpy only，自包含）
import json
import os
import numpy as np

MODS = ["vision", "audio", "env"]
METHODS = ["fixed", "ridge", "consistency", "mlp", "iwwa",
           "iwwa_no_consistency", "iwwa_no_quality"]
SCENARIOS = ["multi_fail", "correlated", "legit_disagree", "unknown_fault", "no_clean_ref"]


# ---------- 資料生成（沿用既有基準的乾淨訊號模型） ----------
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


def rel_of(clean_x, faulty_x):
    mse = np.mean((faulty_x - clean_x) ** 2, axis=1)
    return np.clip(1 / (1 + mse / 0.1), .05, 1)


def apply_fault(x, kind, rng):
    """對整批 x（同一故障類型）注入故障，回傳故障後副本。"""
    x = x.copy()
    n, d = x.shape
    if kind == "clean":
        pass
    elif kind == "noise":
        s = rng.uniform(.25, .65, n)
        x += rng.normal(0, 1, (n, d)) * s[:, None]
    elif kind == "occlusion":
        mask = rng.random((n, d)) < .5
        x = np.where(mask, 0.0, x)
    elif kind == "gain":
        x *= rng.uniform(.15, .45, n)[:, None]
    elif kind == "clip":
        x = np.clip(x * 2.2, -.4, .9)
    elif kind == "drift":            # 未知（新增）：跨維度漸進偏移
        ramp = np.linspace(0, 1, d)[None, :]
        x += ramp * rng.uniform(.5, 1.0, n)[:, None] * rng.choice([-1, 1], n)[:, None]
    elif kind == "swap":             # 未知（新增）：維度置換（接線錯置）
        x = x[:, rng.permutation(d)]
    else:
        raise ValueError(kind)
    return x


def inject_independent(clean, rng, fault_set, mods=MODS):
    """各感官獨立抽故障類型（訓練與未知故障場景用）。"""
    out = {m: v.copy() for m, v in clean.items()}
    rel, lab = {}, {}
    for m in mods:
        n = len(clean[m])
        kind = rng.choice(fault_set, size=n,
                           p=[.4] + [.6 / (len(fault_set) - 1)] * (len(fault_set) - 1))
        for k in fault_set:
            idx = kind == k
            if idx.any():
                out[m][idx] = apply_fault(clean[m][idx], k, rng)
        rel[m] = rel_of(clean[m], out[m])
        lab[m] = kind
    return out, rel, lab


# ---------- 五種測試場景（不進訓練） ----------
def scenario_data(name, n, rng):
    clean = generate_clean(n, rng)
    out = {m: v.copy() for m, v in clean.items()}
    if name == "multi_fail":
        # ① vision+audio 同時故障（故障類型混合），env 乾淨
        for m in ["vision", "audio"]:
            kind = rng.choice(["noise", "occlusion", "gain", "clip"], size=n)
            for k in np.unique(kind):
                idx = kind == k
                out[m][idx] = apply_fault(clean[m][idx], k, rng)
    elif name == "correlated":
        # ② 共同原因：共享嚴重度 s 使 vision/audio 同時退化、程度相關
        s = rng.random(n)
        for m, w in [("vision", 1.0), ("audio", 0.8)]:
            sigma = 0.05 + 0.6 * (w * s + (1 - w) * rng.random(n))
            out[m] = clean[m] + rng.normal(0, 1, clean[m].shape) * sigma[:, None]
    elif name == "legit_disagree":
        # ③ 合理不一致：環境溫度真變（env 與 tactile 同步反映真實新溫度），
        #    vision 本來就量不到溫度 → 跨感官不一致但無任何故障。
        #    真值基準同步改為「變溫後」的乾淨訊號，故真實可靠度 = 1。
        delta = rng.uniform(.6, 1.2, n) * rng.choice([-1, 1], n)
        clean["env"][:, 0] += delta * .6
        clean["tactile"][:, 3] += delta
        out = {m: v.copy() for m, v in clean.items()}
    elif name == "unknown_fault":
        # ④ 未知故障：occlusion/gain/clip ＋ 新增 drift/swap（訓練未見）
        out, rel, _ = inject_independent(
            clean, rng, ["clean", "occlusion", "gain", "clip", "drift", "swap"])
        return clean, out, rel
    elif name == "no_clean_ref":
        # ⑤ 無乾淨參照：三個感官全部帶噪聲退化，無一乾淨
        for m in MODS:
            sigma = rng.uniform(.25, .65, n)
            out[m] = clean[m] + rng.normal(0, 1, clean[m].shape) * sigma[:, None]
    else:
        raise ValueError(name)
    rel = {m: rel_of(clean[m], out[m]) for m in MODS}
    return clean, out, rel


# ---------- 基本模型 ----------
def ridge_fit(X, Y, alpha=1.0):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    return np.linalg.solve(Xb.T @ Xb + alpha * np.eye(Xb.shape[1]), Xb.T @ Y)

def ridge_pred(W, X):
    return np.hstack([X, np.ones((len(X), 1))]) @ W


class MLP:
    """手寫 numpy 小 MLP：輸入標準化 → 32 tanh → sigmoid 輸出，Adam 全批次。"""
    def __init__(self, d_in, hidden=32, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / d_in), (d_in, hidden)); self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, 1));  self.b2 = np.zeros(1)

    def fit(self, X, y, epochs=400, lr=0.01, wd=1e-4):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Xs = (X - self.mu) / self.sd
        y = y[:, None]
        params = [self.W1, self.b1, self.W2, self.b2]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]
        n = len(Xs)
        for t in range(1, epochs + 1):
            h = np.tanh(Xs @ self.W1 + self.b1)
            p = 1 / (1 + np.exp(-(h @ self.W2 + self.b2)))
            dp = 2 * (p - y) * p * (1 - p) / n
            gW2 = h.T @ dp + wd * self.W2; gb2 = dp.sum(0)
            dh = (dp @ self.W2.T) * (1 - h ** 2)
            gW1 = Xs.T @ dh + wd * self.W1; gb1 = dh.sum(0)
            for i, g in enumerate([gW1, gb1, gW2, gb2]):
                m_adam[i] = .9 * m_adam[i] + .1 * g
                v_adam[i] = .999 * v_adam[i] + .001 * g ** 2
                params[i] -= lr * (m_adam[i] / (1 - .9 ** t)) / (np.sqrt(v_adam[i] / (1 - .999 ** t)) + 1e-8)
        self.W1, self.b1, self.W2, self.b2 = params
        return self

    def predict(self, X):
        h = np.tanh(((X - self.mu) / self.sd) @ self.W1 + self.b1)
        return (1 / (1 + np.exp(-(h @ self.W2 + self.b2))))[:, 0]


# ---------- 特徵 ----------
class FeatureExtractor:
    """品質特徵（4）＋一致性殘差（2）。跨感官預測器以乾淨訓練資料擬合。"""
    def fit(self, clean):
        self.cross = {}
        for m in MODS:
            others = np.hstack([clean[o] for o in MODS if o != m])
            self.cross[m] = ridge_fit(others, clean[m], alpha=10.0)
        return self

    def features(self, data, m):
        x = data[m]
        others = np.hstack([data[o] for o in MODS if o != m])
        resid = np.mean((x - ridge_pred(self.cross[m], others)) ** 2, axis=1)
        quality = np.column_stack([np.abs(x).mean(1), x.std(1),
                                   (np.abs(x) > 1.2).mean(1),
                                   np.abs(np.diff(x, axis=1)).mean(1)])
        consistency = np.column_stack([resid, np.sqrt(resid)])
        return quality, consistency


def pick(feats, kind):
    q, c = feats
    if kind == "quality":
        return q
    if kind == "consistency":
        return c
    return np.hstack([q, c])


# ---------- 估計器群（同一訓練／驗證資料，各方法獨立） ----------
class Assessors:
    def fit(self, clean_tr, fault_tr, rel_tr, fault_val, rel_val, seed):
        self.fx = FeatureExtractor().fit(clean_tr)
        self.models = {}   # (method, mod) -> dict
        for m in MODS:
            f_tr, f_val = self.fx.features(fault_tr, m), self.fx.features(fault_val, m)
            y_tr, y_val = rel_tr[m], rel_val[m]

            def store(method, raw_tr_fn, raw_val, feat_kind=None):
                raw_val = np.clip(raw_val, .05, 1)
                entry = {"raw": raw_tr_fn, "feat_kind": feat_kind}
                # 全域固定寬度區間（非 IWWA 對照用）
                entry["global_half"] = float(np.quantile(np.abs(raw_val - y_val), .90))
                self.models[(method, m)] = entry
                return entry

            # fixed
            store("fixed", lambda f, n=None: np.full(len(f[0]), .7),
                  np.full(len(y_val), .7))
            # ridge（僅品質）
            W = ridge_fit(pick(f_tr, "quality"), y_tr[:, None])
            store("ridge", lambda f, W=W: ridge_pred(W, pick(f, "quality"))[:, 0],
                  ridge_pred(W, pick(f_val, "quality"))[:, 0], "quality")
            # consistency（僅殘差公式，c 以訓練 MAE 網格選）
            resid_tr = f_tr[1][:, 0]
            c_best = min([.01, .02, .05, .1, .2, .5],
                         key=lambda c: np.abs(np.clip(1 / (1 + resid_tr / c), .05, 1) - y_tr).mean())
            store("consistency",
                  lambda f, c=c_best: 1 / (1 + f[1][:, 0] / c),
                  1 / (1 + f_val[1][:, 0] / c_best), "consistency")
            # mlp（品質＋一致性，點估計）
            mlp = MLP(6, seed=seed).fit(pick(f_tr, "both"), y_tr)
            store("mlp", lambda f, mlp=mlp: mlp.predict(pick(f, "both")),
                  mlp.predict(pick(f_val, "both")), "both")
            # iwwa 與消融：嶺迴歸點估計 ＋ 分箱校準 ＋ 異質區間
            for method, kind in [("iwwa", "both"),
                                 ("iwwa_no_consistency", "quality"),
                                 ("iwwa_no_quality", "consistency")]:
                W = ridge_fit(pick(f_tr, kind), y_tr[:, None])
                raw_fn = lambda f, W=W, kind=kind: ridge_pred(W, pick(f, kind))[:, 0]
                raw_val = np.clip(raw_fn(f_val), .05, 1)
                entry = store(method, raw_fn, raw_val, kind)
                # 分箱校準：驗證集 raw 分位數分箱 → 箱內真實平均，線性內插
                qs = np.quantile(raw_val, np.linspace(0, 1, 11))
                qs[0], qs[-1] = .0, 1.0
                centers, means = [], []
                for i in range(10):
                    idx = (raw_val >= qs[i]) & (raw_val <= qs[i + 1] if i == 9 else raw_val < qs[i + 1])
                    if idx.sum() >= 20:
                        centers.append(raw_val[idx].mean()); means.append(y_val[idx].mean())
                entry["cal_x"] = np.array(centers); entry["cal_y"] = np.array(means)
                cal_val = np.interp(raw_val, entry["cal_x"], entry["cal_y"])
                # 異質不確定性：由同組特徵預測 |校準後誤差|，共形倍率定 90%
                err_val = np.abs(cal_val - y_val)
                Wsig = ridge_fit(pick(f_val, kind), err_val[:, None], alpha=10.0)
                sig_val = np.clip(ridge_pred(Wsig, pick(f_val, kind))[:, 0], 0, None) + .02
                entry["Wsig"] = Wsig
                entry["k"] = float(np.quantile(err_val / sig_val, .90))
        return self

    def estimate(self, data, method):
        """回傳 (est dict, lo dict, hi dict)。"""
        est, lo, hi = {}, {}, {}
        for m in MODS:
            f = self.fx.features(data, m)
            e = self.models[(method, m)]
            raw = np.clip(e["raw"](f), .05, 1)
            if "cal_x" in e:  # IWWA 系：校準＋自適應區間
                point = np.clip(np.interp(raw, e["cal_x"], e["cal_y"]), .05, 1)
                sig = np.clip(ridge_pred(e["Wsig"], pick(f, e["feat_kind"]))[:, 0], 0, None) + .02
                half = e["k"] * sig
            else:             # 對照系：原始點估計＋固定寬度區間
                point = raw
                half = np.full(len(raw), e["global_half"])
            est[m] = point
            lo[m] = np.clip(point - half, 0, 1)
            hi[m] = np.clip(point + half, 0, 1)
        return est, lo, hi


def downstream_x(data, rel):
    parts = []
    for m in MODS:
        parts += [data[m], data[m] * rel[m][:, None]]
    parts.append(np.column_stack([rel[m] for m in MODS]))
    return np.hstack(parts)


# ---------- 指標 ----------
def auroc(scores, labels):
    if labels.sum() == 0 or labels.sum() == len(labels):
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # 平均秩處理同分
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    pos = labels == 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2)
                 / (pos.sum() * (~pos).sum()))


def ece(est, true, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        idx = (est >= edges[i]) & (est <= edges[i + 1] if i == bins - 1 else est < edges[i + 1])
        if idx.sum():
            total += idx.mean() * abs(est[idx].mean() - true[idx].mean())
    return float(total)


def evaluate(est, lo, hi, true_rel, clean, data, down_W):
    e = np.concatenate([est[m] for m in MODS])
    t = np.concatenate([true_rel[m] for m in MODS])
    lo_v = np.concatenate([lo[m] for m in MODS])
    hi_v = np.concatenate([hi[m] for m in MODS])
    fault = (t < .5).astype(int)
    healthy = t >= .5
    pred = ridge_pred(down_W, downstream_x(data, est))
    return {
        "rel_mae": float(np.abs(e - t).mean()),
        "fault_auroc": auroc(1 - e, fault),
        "false_alarm_rate": float((e[healthy] < .5).mean()) if healthy.any() else None,
        "ece": ece(e, t),
        "coverage90": float(((t >= lo_v) & (t <= hi_v)).mean()),
        "interval_width": float((hi_v - lo_v).mean()),
        "tactile_mse": float(np.mean((pred - clean["tactile"]) ** 2)),
        "mae_by_mod": {m: float(np.abs(est[m] - true_rel[m]).mean()) for m in MODS},
    }


def run_seed(seed):
    rng = np.random.default_rng(seed)
    clean_tr = generate_clean(4000, rng)
    fault_tr, rel_tr, _ = inject_independent(clean_tr, rng, ["clean", "noise"])
    clean_val = generate_clean(2000, rng)
    fault_val, rel_val, _ = inject_independent(clean_val, rng, ["clean", "noise"])
    assessors = Assessors().fit(clean_tr, fault_tr, rel_tr, fault_val, rel_val, seed)
    down_W = ridge_fit(downstream_x(fault_tr, rel_tr), clean_tr["tactile"])
    out = {}
    for scen in SCENARIOS:
        clean, data, true_rel = scenario_data(scen, 2000, rng)
        out[scen] = {}
        for method in METHODS + ["oracle"]:
            if method == "oracle":
                est = true_rel
                lo = {m: np.clip(true_rel[m] - .0, 0, 1) for m in MODS}
                hi = lo
            else:
                est, lo, hi = assessors.estimate(data, method)
            out[scen][method] = evaluate(est, lo, hi, true_rel, clean, data, down_W)
    return out


def summarize(runs):
    summary, paired = {}, {}
    for scen in SCENARIOS:
        summary[scen] = {}
        for method in METHODS + ["oracle"]:
            summary[scen][method] = {}
            for metric in ["rel_mae", "fault_auroc", "false_alarm_rate", "ece",
                           "coverage90", "interval_width", "tactile_mse"]:
                vals = [r[scen][method][metric] for r in runs
                        if r[scen][method][metric] is not None]
                summary[scen][method][metric] = (
                    {"mean": round(float(np.mean(vals)), 4),
                     "std": round(float(np.std(vals)), 4), "n_seeds": len(vals)}
                    if vals else None)
            summary[scen][method]["mae_by_mod"] = {
                m: round(float(np.mean([r[scen][method]["mae_by_mod"][m] for r in runs])), 4)
                for m in MODS}
        # 配對差（IWWA − 對照）95% CI，逐種子配對
        paired[scen] = {}
        for other in METHODS:
            if other == "iwwa":
                continue
            paired[scen][f"iwwa_minus_{other}"] = {}
            for metric in ["rel_mae", "tactile_mse", "ece"]:
                diffs = np.array([r[scen]["iwwa"][metric] - r[scen][other][metric]
                                  for r in runs])
                se = diffs.std(ddof=1) / np.sqrt(len(diffs))
                paired[scen][f"iwwa_minus_{other}"][metric] = {
                    "mean_diff": round(float(diffs.mean()), 4),
                    "ci95": [round(float(diffs.mean() - 1.96 * se), 4),
                             round(float(diffs.mean() + 1.96 * se), 4)]}
    return summary, paired


if __name__ == "__main__":
    seeds = list(range(10))
    runs = [run_seed(s) for s in seeds]
    summary, paired = summarize(runs)
    result = {"seeds": seeds, "methods": METHODS, "scenarios": SCENARIOS,
              "summary": summary, "paired_diff_iwwa": paired, "runs": runs}
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "reliability_round3_results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    # 主控台摘要表：各場景 rel_mae / 誤報率 / 覆蓋率 / 下游 MSE
    for scen in SCENARIOS:
        print(f"\n== {scen} ==")
        print(f"{'method':<24}{'MAE':>8}{'AUROC':>8}{'FAR':>8}{'ECE':>8}{'Cov90':>8}{'Width':>8}{'MSE':>9}")
        for method in METHODS + ["oracle"]:
            s = summary[scen][method]
            def g(k):
                return f"{s[k]['mean']:.3f}" if s[k] else "  -  "
            print(f"{method:<24}{g('rel_mae'):>8}{g('fault_auroc'):>8}"
                  f"{g('false_alarm_rate'):>8}{g('ece'):>8}{g('coverage90'):>8}"
                  f"{g('interval_width'):>8}{g('tactile_mse'):>9}")
    print(f"\n結果已寫入 {out_path}")
