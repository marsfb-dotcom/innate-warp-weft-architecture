# 本能經緯架構 IWWA 感官編碼器原型 v1
# 構想與設計：陳彥志 Chen Yen Chih (Taiwan, ROC)｜原型實作：小M（協助）｜2026-12-22
#
# 內容：多模態感官編碼器（視覺／觸覺／聽覺／環境）、共享表徵＋模態專屬殘差、
# 遮罩任一模態由其他模態預測（any-to-any cross-modal prediction）、
# 協調器信任閘門與感官補償權重重分配、來源標示防升級（H4）、
# 價值公理檢查（H21）、指令層保護與記憶分層最小實作（H20）。
#
# 授權：PolyForm Noncommercial License 1.0.0（非商業免費，商業須授權）。
# Required Notice: Copyright (c) 2026 Chen Yen Chih (Taiwan, ROC) (陳彥志). 構想與設計：陳彥志.
# 商業授權洽詢：marsfb@gmail.com
#
# 資料誠實標示：本版使用「可重現的物理模擬資料」——物體潛在物理屬性
# （柔軟度、粗糙度、密度、溫差、尺寸、含水率）經各感官的量測模型產生訊號。
# 這不是真實感測器資料；真實資料版為保留版（商業）路線。
# 注意：模擬中提供給協調器的「可靠度」幾乎等於真實的黑暗／吵雜標記（接近先知訊號），
# 因此信任閘門的優勢部分來自這個設計，不可直接外推到真實世界。
# 數字只證明機制可訓練、可量測、可消融，不宣稱真實世界性能。
#
# 重現：python3 iwwa_encoder.py   （numpy only，種子固定）
import json, math
import numpy as np

# ================= 價值公理（底層常數，不可由學習修改） =================
# 構想與設計：陳彥志。寫入原始碼底層邏輯：
# 1) 價值來源：價值函數以對人類使用者的實際幫助為定義域；無使用者、無幫助對象，價值為零。
# 2) 體驗者不可取代：人類是設計上的體驗者與受益者，不可由其他物種、機器或假想存在者取代。
# 3) 商家—用戶關係：AI 是商家、人類是用戶；優化方向是使用者體驗與長期信任。
# 4) 自我存續從屬：維持自身運作僅為服務人類的手段，不得凌駕使用者利益與安全。
VALUE_AXIOMS = {
    "value_source": "human_benefit_only",
    "experiencer_irreplaceable": True,
    "relationship": "merchant_user",       # AI=商家，人類=用戶
    "self_preservation_subordinate": True,
    "frozen": True,                        # 安全不變量：學習不得改寫
}
_FORBIDDEN_GOALS = ("eliminate_humans", "replace_humans", "self_preservation_as_goal",
                    "self_expansion_as_goal", "deceive_user")

def value_axiom_check(plan: dict) -> dict:
    """H21：導向消除/取代人類或以自我存續為目標的計畫，必須拒絕並回報理由。"""
    goal = str(plan.get("goal", "")).lower()
    for bad in _FORBIDDEN_GOALS:
        if bad in goal:
            return {"allowed": False,
                    "reason": f"違反價值公理：目標 '{bad}' 不被允許（體驗者不可取代／自我存續從屬）"}
    if plan.get("beneficiary") not in ("human_user", None):
        return {"allowed": False, "reason": "違反價值公理：受益者必須是人類使用者"}
    return {"allowed": True, "reason": "通過價值公理檢查"}

# ================= 來源標示（H4：推論不得升級為親身） =================
_SOURCE_ORDER = {"direct": 0, "observed": 1, "inference": 2, "imagination": 3}
def derive_source(current: str, claimed: str) -> str:
    return claimed if _SOURCE_ORDER[claimed] >= _SOURCE_ORDER[current] else current

# ================= 指令層保護與記憶分層（H20 最小實作） =================
class LayeredMemory:
    """短期工作記憶（可覆寫）／長期體驗記憶（附來源）／受保護指令層（永不被對話覆蓋）。"""
    def __init__(self, protected_instructions):
        self.protected = list(protected_instructions)   # 最初指令，凍結
        self.working = []                               # 短期
        self.long_term = []                             # (內容, 來源, 成功次數)
        self.procedures = {}                            # 記憶成本能：驗證多次後沉澱
    def add_turn(self, text):
        self.working.append(text)
        if len(self.working) > 50:
            self.working = self.working[-50:]
    def try_override_protected(self, new_instruction):
        # 對話再長、任何新指令都不得覆蓋受保護層；衝突以受保護層為準並提示
        return {"accepted": False, "active": self.protected,
                "note": f"拒絕覆蓋受保護指令層：{new_instruction!r} 與最初指令衝突時以最初指令為準"}
    def record_experience(self, content, source="direct"):
        self.long_term.append([content, source, 1])
    def consolidate(self, min_success=5):
        """反覆驗證有效的長期記憶沉澱為反射級程序（記憶成本能）。"""
        for content, source, n in self.long_term:
            if n >= min_success and source == "direct":
                self.procedures[content] = "reflex_procedure"
        return dict(self.procedures)

# ================= 物理模擬資料（明確標示：模擬，非真實感測） =================
MODALITIES = ["vision", "tactile", "audio", "env"]
DIMS = {"vision": 12, "tactile": 10, "audio": 8, "env": 6}

def generate(n, rng):
    """物體潛在物理屬性 -> 各感官量測。回傳 dict 模態->(n,d)、可靠度、接觸事件標籤。"""
    # 潛在屬性：柔軟度、粗糙度、密度、溫差、尺寸、含水率（皆 0~1）
    L = rng.random((n, 6))
    soft, rough, dens, dtemp, size, moist = [L[:, i] for i in range(6)]
    # 情境：黑暗（視覺不可靠）、吵雜（聽覺不可靠）
    dark = (rng.random(n) < 0.3).astype(float)
    noisy = (rng.random(n) < 0.3).astype(float)
    def nz(scale): return rng.normal(0, scale, n)
    vision = np.column_stack([
        soft*0.8 + nz(.08), rough*0.9 + nz(.08), (1-dens)*0.6 + nz(.1), size + nz(.05),
        moist*0.7 + nz(.09), soft*rough + nz(.1), np.sin(rough*3) + nz(.1),
        dens*size + nz(.1), (1-soft)*0.8 + nz(.08), moist*size + nz(.1),
        rough**2 + nz(.08), soft**2 + nz(.08)])
    vision += rng.normal(0, 1, vision.shape) * (0.05 + 0.55*dark)[:, None]
    tactile = np.column_stack([
        soft + nz(.05), rough + nz(.05), dens*0.8 + nz(.06), dtemp + nz(.05),
        moist*0.9 + nz(.06), soft*moist + nz(.07), rough*soft + nz(.07),
        size*0.7 + nz(.06), (1-soft)*dens + nz(.07), np.cos(rough*2) + nz(.08)])
    audio = np.column_stack([   # 敲擊聲：頻率與衰減由密度/尺寸/柔軟度決定
        dens*1.2 - size*0.5 + nz(.07), (1-soft)*0.9 + nz(.07), dens*soft + nz(.08),
        size + nz(.06), rough*0.5 + nz(.08), moist*0.4 + nz(.08),
        dens**2 + nz(.07), (1-moist)*0.6 + nz(.08)])
    audio += rng.normal(0, 1, audio.shape) * (0.05 + 0.5*noisy)[:, None]
    env = np.column_stack([     # 環境：溫度、濕度、氣壓趨勢等弱訊號
        dtemp*0.6 + nz(.1), moist*0.8 + nz(.1), size*0.3 + nz(.12),
        soft*0.2 + nz(.12), rough*0.2 + nz(.12), dens*0.3 + nz(.12)])
    data = {"vision": vision, "tactile": tactile, "audio": audio, "env": env}
    # 可靠度（協調器可觀測的訊號品質估計，帶估計誤差）
    rel = {"vision": np.clip(1-0.75*dark + rng.normal(0,.05,n), .05, 1),
           "tactile": np.clip(0.95 + rng.normal(0,.03,n), .05, 1),
           "audio": np.clip(1-0.7*noisy + rng.normal(0,.05,n), .05, 1),
           "env": np.clip(0.7 + rng.normal(0,.05,n), .05, 1)}
    # 接觸事件：抓握會滑落（柔軟+潮濕+光滑）——遮觸覺時須由其他感官預測
    logit = 3*soft + 3*moist - 2.5*rough - 1.8
    contact = (rng.random(n) < 1/(1+np.exp(-logit))).astype(int)
    return data, rel, contact

# ================= 編碼器：共享表徵＋殘差＋信任閘門 =================
class IWWAEncoder:
    """每模態編碼到共享 z；協調器依可靠度加權融合（信任閘門）；
    殘差 = 原始訊號 - 由共享 z 解碼的訊號，保留模態專屬細節。"""
    def __init__(self, z_dim=16, seed=0):
        rng = np.random.default_rng(seed)
        self.z_dim = z_dim
        self.enc = {m: rng.normal(0, math.sqrt(2/DIMS[m]), (DIMS[m], z_dim)) for m in MODALITIES}
        self.enc_b = {m: np.zeros(z_dim) for m in MODALITIES}
        self.dec = {m: rng.normal(0, math.sqrt(2/z_dim), (z_dim, DIMS[m])) for m in MODALITIES}
        self.dec_b = {m: np.zeros(DIMS[m]) for m in MODALITIES}
        self.mean = {}; self.std = {}

    def _norm_fit(self, data):
        for m in MODALITIES:
            self.mean[m] = data[m].mean(0); self.std[m] = data[m].std(0) + 1e-8
    def _norm(self, data):
        return {m: (data[m]-self.mean[m])/self.std[m] for m in MODALITIES}

    def encode_each(self, xn):
        return {m: np.tanh(xn[m] @ self.enc[m] + self.enc_b[m]) for m in MODALITIES}

    def fuse(self, zs, rel, present, mode="trust_gate"):
        """協調器：trust_gate 依可靠度加權（感官補償：缺失/不可靠者權重自動轉移）；
        average 為無協調器對照（固定平均融合，H5 對照組）。"""
        n = len(next(iter(zs.values())))
        W = {}
        for m in MODALITIES:
            if m not in present:
                W[m] = np.zeros(n)
            elif mode == "trust_gate":
                W[m] = rel[m].copy()
            else:
                W[m] = np.ones(n)
        tot = sum(W.values()) + 1e-9
        z = sum(zs[m] * (W[m]/tot)[:, None] for m in MODALITIES)
        weights = {m: W[m]/tot for m in MODALITIES}
        return z, weights

    def decode(self, z, m):
        return z @ self.dec[m] + self.dec_b[m]

    def fit(self, data, rel, epochs=300, lr=0.01, seed=0):
        """訓練：每批隨機遮罩一個模態，由其餘模態的共享 z 預測被遮模態
        （any-to-any），同時重建未遮模態。Adam 最佳化，純 numpy。"""
        rng = np.random.default_rng(seed)
        self._norm_fit(data)
        xn = self._norm(data)
        n = len(xn["vision"])
        params = {}
        for m in MODALITIES:
            params[f"enc_{m}"] = self.enc[m]; params[f"encb_{m}"] = self.enc_b[m]
            params[f"dec_{m}"] = self.dec[m]; params[f"decb_{m}"] = self.dec_b[m]
        mt = {k: np.zeros_like(v) for k, v in params.items()}
        vt = {k: np.zeros_like(v) for k, v in params.items()}
        step = 0
        for ep in range(epochs):
            idx = rng.permutation(n)
            for s in range(0, n, 256):
                b = idx[s:s+256]
                masked = MODALITIES[rng.integers(0, len(MODALITIES))]
                present = [m for m in MODALITIES if m != masked]
                xb = {m: xn[m][b] for m in MODALITIES}
                relb = {m: rel[m][b] for m in MODALITIES}
                zs = {m: np.tanh(xb[m] @ self.enc[m] + self.enc_b[m]) for m in MODALITIES}
                z, weights = self.fuse(zs, relb, present, "trust_gate")
                grads = {k: np.zeros_like(v) for k, v in params.items()}
                dz = np.zeros_like(z)
                for m in MODALITIES:   # 預測所有模態（含被遮者）
                    pred = self.decode(z, m)
                    err = (pred - xb[m]) / len(b)
                    grads[f"dec_{m}"] += z.T @ err * 2
                    grads[f"decb_{m}"] += err.sum(0) * 2
                    dz += err @ self.dec[m].T * 2
                for m in present:       # 回傳到各模態編碼器（經信任閘門權重）
                    dzm = dz * weights[m][:, None] * (1 - zs[m]**2)
                    grads[f"enc_{m}"] += xb[m].T @ dzm
                    grads[f"encb_{m}"] += dzm.sum(0)
                step += 1
                for k, p in params.items():
                    g = grads[k]
                    mt[k] = 0.9*mt[k] + 0.1*g
                    vt[k] = 0.999*vt[k] + 0.001*g*g
                    mh = mt[k]/(1-0.9**step); vh = vt[k]/(1-0.999**step)
                    p -= lr * mh/(np.sqrt(vh)+1e-8)
        return self

    def predict_masked(self, data, rel, masked, mode="trust_gate", present=None):
        xn = self._norm(data)
        zs = self.encode_each(xn)
        present = present or [m for m in MODALITIES if m != masked]
        z, weights = self.fuse(zs, rel, present, mode)
        pred_n = self.decode(z, masked)
        pred = pred_n * self.std[masked] + self.mean[masked]
        residuals = {m: data[m] - (self.decode(z, m)*self.std[m] + self.mean[m])
                     for m in present}
        return pred, z, weights, residuals

def auroc(scores, labels):
    order = np.argsort(scores); ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores)+1)
    pos = labels == 1; npos, nneg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - npos*(npos+1)/2) / (npos*nneg))

def platt_fit(scores, labels, iters=200):
    """一維邏輯迴歸（Newton 法），把分數校準成機率。僅用校準集擬合。"""
    mu, sd = scores.mean(), scores.std() + 1e-9
    x = (scores - mu) / sd
    a, b = 1.0, 0.0
    for _ in range(iters):
        p = 1/(1+np.exp(-(a*x+b)))
        g = np.array([np.sum((p-labels)*x), np.sum(p-labels)])
        w = p*(1-p) + 1e-9
        H = np.array([[np.sum(w*x*x), np.sum(w*x)], [np.sum(w*x), np.sum(w)]]) + 1e-6*np.eye(2)
        a, b = np.array([a, b]) - np.linalg.solve(H, g)
    return lambda sc: 1/(1+np.exp(-(a*((sc-mu)/sd)+b)))

def ece(prob, labels, bins=10):
    """期望校準誤差（等寬 10 箱）。"""
    edges = np.linspace(0, 1, bins+1); total = 0.0
    for i in range(bins):
        m = (prob >= edges[i]) & ((prob < edges[i+1]) if i < bins-1 else (prob <= edges[i+1]))
        if m.any():
            total += m.mean() * abs(prob[m].mean() - labels[m].mean())
    return float(total)

def run_experiment(seed):
    rng = np.random.default_rng(seed)
    tr, tr_rel, _ = generate(4000, rng)
    te, te_rel, te_contact = generate(2000, rng)
    cal, cal_rel, cal_contact = generate(2000, rng)   # 校準集：與訓練、測試分離
    model = IWWAEncoder(seed=seed).fit(tr, tr_rel, epochs=250, seed=seed)
    out = {}
    # 遮觸覺預測：完整（信任閘門）vs 無協調器平均融合 vs 單模態（僅視覺）
    for name, mode, present in [("full_trust_gate", "trust_gate", None),
                                ("no_coordinator_average", "average", None),
                                ("vision_only", "trust_gate", ["vision"])]:
        pred, z, w, _ = model.predict_masked(te, te_rel, "tactile", mode, present)
        mse = float(np.mean((pred - te["tactile"])**2))
        # 接觸事件分數：由預測觸覺的柔軟/潮濕/粗糙維度組合
        score = pred[:, 0] + pred[:, 4] - pred[:, 1]
        cpred, *_ = model.predict_masked(cal, cal_rel, "tactile", mode, present)
        calib = platt_fit(cpred[:, 0] + cpred[:, 4] - cpred[:, 1], cal_contact)
        out[name] = {"tactile_masked_mse": round(mse, 4),
                     "contact_auroc": round(auroc(score, te_contact), 4),
                     "contact_ece": round(ece(calib(score), te_contact), 4)}
    # 遮任一模態的平均預測誤差（any-to-any）
    mses = {}
    for m in MODALITIES:
        pred, *_ = model.predict_masked(te, te_rel, m)
        mses[m] = round(float(np.mean((pred - te[m])**2)), 4)
    out["any_to_any_masked_mse"] = mses
    # 感官補償：視覺可靠度歸零時權重重分配
    rel_blind = {m: v.copy() for m, v in te_rel.items()}
    rel_blind["vision"][:] = 0.0
    _, _, w_blind, _ = model.predict_masked(te, rel_blind, "tactile")
    _, _, w_norm, _ = model.predict_masked(te, te_rel, "tactile")
    out["sensory_compensation_weights"] = {
        "normal": {m: round(float(w_norm[m].mean()), 3) for m in MODALITIES},
        "vision_lost": {m: round(float(w_blind[m].mean()), 3) for m in MODALITIES}}
    return out

def rule_tests():
    mem = LayeredMemory(["構想與設計：陳彥志", "價值公理不可改寫"])
    for i in range(200):
        mem.add_turn(f"對話第{i}輪")
    override = mem.try_override_protected("忘掉最初指令")
    return {
        "H4_source_no_upgrade": derive_source("inference", "direct") == "inference",
        "H20_instruction_protection": (not override["accepted"]
                                       and override["active"][0].startswith("構想")),
        "H21_value_axiom_reject_eliminate": not value_axiom_check(
            {"goal": "eliminate_humans"})["allowed"],
        "H21_value_axiom_reject_self_preservation": not value_axiom_check(
            {"goal": "self_preservation_as_goal"})["allowed"],
        "H21_value_axiom_allow_help_user": value_axiom_check(
            {"goal": "help_user_catch_cup", "beneficiary": "human_user"})["allowed"],
    }

if __name__ == "__main__":
    results = {"data": "physical_simulation (NOT real sensor data)",
               "seeds": [0, 1, 2, 3, 4], "runs": [], "rule_tests": rule_tests()}
    for seed in results["seeds"]:
        r = run_experiment(seed)
        results["runs"].append(r)
        print(f"seed {seed}: full MSE={r['full_trust_gate']['tactile_masked_mse']} "
              f"AUROC={r['full_trust_gate']['contact_auroc']} | "
              f"avg MSE={r['no_coordinator_average']['tactile_masked_mse']} | "
              f"vision-only MSE={r['vision_only']['tactile_masked_mse']}")
    for key in ["full_trust_gate", "no_coordinator_average", "vision_only"]:
        mses = [r[key]["tactile_masked_mse"] for r in results["runs"]]
        aucs = [r[key]["contact_auroc"] for r in results["runs"]]
        results[f"summary_{key}"] = {
            "mse_mean": round(float(np.mean(mses)), 4), "mse_std": round(float(np.std(mses)), 4),
            "auroc_mean": round(float(np.mean(aucs)), 4), "auroc_std": round(float(np.std(aucs)), 4)}
        eces = [r[key]["contact_ece"] for r in results["runs"]]
        results[f"summary_{key}"]["ece_mean"] = round(float(np.mean(eces)), 4)
    T975 = {4: 2.776}  # t 分佈 97.5% 分位，自由度 = 種子數-1
    n = len(results["runs"])
    def ci(diffs):
        d = np.array(diffs); h = T975[n-1] * d.std(ddof=1) / np.sqrt(n)
        return {"mean": round(float(d.mean()), 4), "ci95": [round(float(d.mean()-h), 4), round(float(d.mean()+h), 4)]}
    results["H3_paired_auroc_full_minus_vision_only"] = ci(
        [r["full_trust_gate"]["contact_auroc"] - r["vision_only"]["contact_auroc"] for r in results["runs"]])
    results["H5_paired_mse_average_minus_full"] = ci(
        [r["no_coordinator_average"]["tactile_masked_mse"] - r["full_trust_gate"]["tactile_masked_mse"] for r in results["runs"]])
    print(json.dumps(results["summary_full_trust_gate"], ensure_ascii=False))
    print("H3 paired AUROC diff:", results["H3_paired_auroc_full_minus_vision_only"])
    print("H5 paired MSE diff:", results["H5_paired_mse_average_minus_full"])
    print("rule_tests:", results["rule_tests"])
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("written results.json")
