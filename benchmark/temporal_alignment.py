# IWWA 1.5 P0：Temporal Alignment / Event Tracking 最小可驗證版
# 構想與設計：陳彥志 Chen Yen Chih (Taiwan, ROC)｜2026-12-22
# 授權：PolyForm Noncommercial License 1.0.0（非商業免費，商業須授權 marsfb@gmail.com）
# Required Notice: Copyright (c) 2026 Chen Yen Chih (Taiwan, ROC) (陳彥志).
#
# 場景：同一物體事件（杯子掉落）在視覺/聽覺/觸覺以不同延遲出現；
#       另有單感官干擾事件（只有聲音、沒有對應視覺）造成衝突。
# 模組：互相關估延遲 -> 延遲校正後事件關聯 -> 未匹配事件標衝突/unresolved
#       -> 狀態修正（校正前後關聯錯誤率對照）。
# 對照：不做時間校正（假設零延遲、窄匹配窗）基準。
# 誠實聲明：模擬一維事件脈衝串流，非真實感測器；延遲為整數步。
# 重現：python3 temporal_alignment.py
import json
import numpy as np

MODS = ["vision", "audio", "tactile"]
TRUE_DELAY_RANGE = {"vision": (0, 2), "audio": (3, 7), "tactile": (1, 5)}  # 步

def make_stream(rng, T=300, n_events=12, n_distract=4):
    """回傳 signals dict、真實延遲、共享事件時刻、干擾事件 (時刻, 感官)。"""
    delays = {m: int(rng.integers(lo, hi+1)) for m, (lo, hi) in TRUE_DELAY_RANGE.items()}
    events = np.sort(rng.choice(np.arange(20, T-20), size=n_events, replace=False))
    # 事件間隔至少 8 步，避免脈衝重疊混淆（限制，報告中揭露）
    events = events[np.concatenate([[True], np.diff(events) >= 8])]
    distract = [(int(rng.integers(20, T-20)), MODS[rng.integers(0, 3)]) for _ in range(n_distract)]
    sig = {m: rng.normal(0, .08, T) for m in MODS}
    pulse = np.array([.3, 1.0, .55, .2])
    for t in events:
        for m in MODS:
            s = t + delays[m] + int(rng.integers(-1, 2))  # 逐事件抖動 ±1 步
            sig[m][s:s+4] += pulse * rng.uniform(.8, 1.2)
    for t, m in distract:
        s = t + delays[m]
        if s + 4 < T: sig[m][s:s+4] += pulse * rng.uniform(.8, 1.2)
    return sig, delays, events, distract

def detect_peaks(x, thresh=.45):
    peaks = [t for t in range(1, len(x)-1) if x[t] > thresh and x[t] >= x[t-1] and x[t] >= x[t+1]]
    out = []
    for t in peaks:  # 非極大抑制：6 步內只留最高
        if out and t - out[-1] < 6:
            if x[t] > x[out[-1]]: out[-1] = t
        else: out.append(t)
    return np.array(out, dtype=int)

def estimate_delay(ref, x, max_lag=10):
    """互相關估 x 相對 ref 的延遲（正值＝x 較晚）。"""
    best, best_v = 0, -1e18
    for lag in range(-2, max_lag+1):
        if lag >= 0: v = np.dot(ref[:len(ref)-lag or None], x[lag:]) if lag else np.dot(ref, x)
        else: v = np.dot(ref[-lag:], x[:lag])
        if v > best_v: best, best_v = lag, v
    return best

def associate(peaks, delays_est, window=2):
    """以視覺為錨，校正延遲後匹配其他感官峰值；回傳匹配事件與未匹配峰值。"""
    matched, used = [], {m: set() for m in MODS}
    for i, tv in enumerate(peaks["vision"]):
        t0 = tv - delays_est["vision"]
        group = {"vision": tv}
        for m in ["audio", "tactile"]:
            cand = [(abs((p - delays_est[m]) - t0), j, p) for j, p in enumerate(peaks[m])
                    if j not in used[m] and abs((p - delays_est[m]) - t0) <= window]
            if cand:
                _, j, p = min(cand); group[m] = p; used[m].add(j)
        used["vision"].add(i)
        matched.append((t0, group))
    unmatched = {m: [p for j, p in enumerate(peaks[m]) if j not in used[m]] for m in MODS}
    return matched, unmatched

def score(matched, unmatched, events, distract, delays):
    """完整事件＝三感官齊全且時刻對上真實事件；衝突偵測＝干擾峰值被標未匹配。"""
    true_set = set(int(t) for t in events)
    full = [t0 for t0, g in matched if len(g) == 3]
    tp = sum(1 for t0 in full if any(abs(t0 - t) <= 2 for t in true_set))
    precision = tp / len(full) if full else 0.0
    recall = tp / len(true_set) if true_set else 0.0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    # 衝突：干擾事件峰值應落在 unmatched
    caught = 0
    for t, m in distract:
        peak_t = t + delays[m] + 1
        if any(abs(p - peak_t) <= 2 for p in unmatched[m]):
            caught += 1
        elif m == "vision" and any(abs(g.get("vision", -99) - peak_t) <= 2 and len(g) < 3
                                   for _, g in matched):
            caught += 1  # 只有視覺、無其他感官佐證 -> 標 unresolved/衝突
    return {"precision": precision, "recall": recall, "f1": f1,
            "conflict_caught_rate": caught/len(distract) if distract else 1.0,
            "n_full": len(full), "n_true": len(true_set)}

def run_seed(seed, n_streams=30):
    rng = np.random.default_rng(seed)
    agg = {"aligned": [], "baseline_no_correction": []}
    delay_err = []
    for _ in range(n_streams):
        sig, delays, events, distract = make_stream(rng)
        peaks = {m: detect_peaks(sig[m]) for m in MODS}
        est = {"vision": 0}
        for m in ["audio", "tactile"]:
            est[m] = estimate_delay(sig["vision"], sig[m])
            delay_err.append(abs((est[m] - est["vision"]) - (delays[m] - delays["vision"])))
        # 對齊版：估計延遲（vision 錨點延遲未知，以相對延遲校正，事件時刻偏移常數）
        matched, unmatched = associate(peaks, est)
        # 評分時事件時刻以 vision 延遲為基準平移
        agg["aligned"].append(score([(t0 - delays["vision"] - 1, g) for t0, g in matched],
                                     unmatched, events, distract, delays))
        zero = {m: 0 for m in MODS}
        matched_b, unmatched_b = associate(peaks, zero)
        agg["baseline_no_correction"].append(
            score([(t0 - delays["vision"] - 1, g) for t0, g in matched_b], unmatched_b, events, distract, delays))
    out = {"delay_mae_steps": round(float(np.mean(delay_err)), 4)}
    for name, rows in agg.items():
        out[name] = {k: round(float(np.mean([r[k] for r in rows])), 4)
                     for k in ["precision", "recall", "f1", "conflict_caught_rate"]}
    return out

if __name__ == "__main__":
    seeds = [0, 1, 2, 3, 4]
    runs = [run_seed(s) for s in seeds]
    summary = {"delay_mae_steps": {"mean": round(float(np.mean([r["delay_mae_steps"] for r in runs])), 4),
                                   "std": round(float(np.std([r["delay_mae_steps"] for r in runs])), 4)}}
    for name in ["aligned", "baseline_no_correction"]:
        summary[name] = {k: {"mean": round(float(np.mean([r[name][k] for r in runs])), 4),
                             "std": round(float(np.std([r[name][k] for r in runs])), 4)}
                         for k in runs[0][name]}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    json.dump({"seeds": seeds, "summary": summary, "runs": runs},
              open("temporal_alignment_results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
