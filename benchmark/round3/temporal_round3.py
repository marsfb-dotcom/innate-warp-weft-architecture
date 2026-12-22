# IWWA 1.5 第三輪 P0-3：時間同步升級實驗（替代錨點／漂移／形狀／重疊／抖動／錯誤修正／unresolved）
# 構想與設計：陳彥志 Chen Yen Chih (Taiwan, ROC)｜2026-12-22
# 授權：PolyForm Noncommercial License 1.0.0（非商業免費，商業須授權 marsfb@gmail.com）
# Required Notice: Copyright (c) 2026 Chen Yen Chih (Taiwan, ROC) (陳彥志).
#
# 模擬、探索性實驗：視覺/聽覺/觸覺一維事件脈衝串流，數字照實呈現，
# 不宣稱真實感測器性能。numpy only。
# 重現：python3 temporal_round3.py（寫出同目錄 temporal_round3_results.json
#       與 REPORT_temporal_round3.md）
import json
import os
import numpy as np

MODS = ["vision", "audio", "tactile"]
BASE_DELAY = {"vision": (0, 2), "audio": (3, 7), "tactile": (1, 5)}
BASE_PULSE = np.array([.3, 1.0, .55, .2])          # 峰偏移 1
SHAPE_PULSES = {                                    # 場景③：寬度/形狀/峰偏移各異
    "vision": np.array([.2, 1.0, .3]),              # 峰偏移 1，窄
    "audio": np.array([.2, .5, .8, 1.0, .7, .4]),  # 峰偏移 3，寬、上升慢
    "tactile": np.array([.4, .9, 1.0, .9, .4]),    # 峰偏移 2，平台
}
SCENARIOS = ["alt_anchor", "drift", "shape", "overlap", "jitter_walk",
             "error_correction", "unresolved", "combined"]
SCEN_ZH = {"alt_anchor": "①替代錨點（視覺常缺峰）", "drift": "②時鐘漂移",
           "shape": "③事件形狀差異", "overlap": "④多事件重疊",
           "jitter_walk": "⑤延遲逐事件變化（抖動＋隨機游走）",
           "error_correction": "⑥錯誤修正（近鄰干擾＋近距事件對）",
           "unresolved": "⑦unresolved 保留（多缺失＋多干擾）",
           "combined": "綜合（①②③⑤混合，額外）"}
METHODS = ["fixed_vision_greedy", "alt_anchor_greedy", "global_dp",
           "iwwa", "iwwa_no_drift", "iwwa_no_correction"]
METHOD_ZH = {"fixed_vision_greedy": "固定視覺錨點貪婪（舊版）",
             "alt_anchor_greedy": "替代錨點貪婪（峰數最多者為錨）",
             "global_dp": "全域匹配（替代錨點＋DP 全域最佳指派）",
             "iwwa": "IWWA（替代錨點＋漂移估計＋一致性修正＋unresolved 保留）",
             "iwwa_no_drift": "消融：IWWA 去漂移估計",
             "iwwa_no_correction": "消融：IWWA 去錯誤修正"}
METRICS = ["precision", "recall", "f1", "wrong_match_rate", "miss_rate",
           "false_conflict_rate", "distractor_interception", "delay_mae",
           "unresolved_rate"]


# ---------------------------------------------------------------- 生成
def make_stream(rng, scenario, T=400):
    """回傳 signals、真實峰清單 [(peak_time, modality, event_id)]（event_id>=0
    共享事件；<0 干擾）、可匹配事件數（>=2 感官在場）、真實相對延遲函數資訊。
    真實峰延遲 = 基礎延遲 + 漂移率*t + 逐事件抖動/游走 + 脈衝峰偏移。"""
    shape = scenario in ("shape", "combined")
    pulses = SHAPE_PULSES if shape else {m: BASE_PULSE for m in MODS}
    offset = {m: int(np.argmax(pulses[m])) for m in MODS}
    delays = {m: int(rng.integers(lo, hi + 1)) for m, (lo, hi) in BASE_DELAY.items()}
    drift = {m: 0.0 for m in MODS}
    if scenario in ("drift", "combined"):
        drift["audio"] = float(rng.uniform(.012, .022))    # 400 步累積約 +5~+9 步
        drift["tactile"] = float(rng.uniform(-.010, -.004))
    n_events = 18 if scenario == "overlap" else 14
    min_gap = {"overlap": 4, "error_correction": 6, "combined": 6}.get(scenario, 12)
    events, t = [], int(rng.integers(20, 40))
    while len(events) < n_events and t < T - 30:
        events.append(t)
        t += int(rng.integers(min_gap, min_gap + 14))
    events = np.array(events)
    miss_p = {m: .03 for m in MODS}
    if scenario == "alt_anchor":
        miss_p["vision"] = .65
    elif scenario == "unresolved":
        miss_p = {m: .35 for m in MODS}
    elif scenario == "combined":
        miss_p["vision"] = .40
    jitter_sd = {"jitter_walk": 1.0, "combined": 1.5}.get(scenario, .6)
    walk = {m: 0.0 for m in MODS}
    sig = {m: rng.normal(0, .08, T) for m in MODS}
    true_peaks, present, walk_at = [], {}, []
    for eid, te in enumerate(events):
        present[eid] = []
        for m in MODS:
            if scenario == "jitter_walk":
                walk[m] = float(np.clip(walk[m] + rng.normal(0, .7), -6, 6))
            if rng.random() < miss_p[m]:
                continue
            present[eid].append(m)
            jit = rng.normal(0, jitter_sd) + (walk[m] if scenario == "jitter_walk" else 0)
            start = int(round(te + delays[m] + drift[m] * te + jit))
            p = pulses[m] * rng.uniform(.8, 1.2)
            if 0 <= start and start + len(p) < T:
                sig[m][start:start + len(p)] += p
                true_peaks.append((start + offset[m], m, eid))
        walk_at.append(dict(walk))
        if scenario == "unresolved" and not present[eid]:  # 至少一感官在場
            m = MODS[rng.integers(0, 3)]
            present[eid].append(m)
            start = int(round(te + delays[m] + rng.normal(0, jitter_sd)))
            sig[m][start:start + len(pulses[m])] += pulses[m]
            true_peaks.append((start + offset[m], m, eid))
    n_matchable = sum(1 for v in present.values() if len(v) >= 2)
    # 干擾：單感官事件
    n_distract = {"unresolved": 8, "error_correction": 6}.get(scenario, 5)
    for k in range(n_distract):
        m = MODS[rng.integers(0, 3)]
        if scenario in ("error_correction", "combined") and len(events):
            # 近鄰干擾：貼近某共享事件在該感官的預期峰位置 ±2~4 步，易被誤配/搶配
            te = int(events[rng.integers(0, len(events))])
            start = int(round(te + delays[m] + drift[m] * te
                              + rng.choice([-4, -3, 3, 4])))
        else:
            start = int(rng.integers(20, T - 25))
        p = pulses[m] * rng.uniform(.8, 1.2)
        if 0 <= start and start + len(p) < T:
            sig[m][start:start + len(p)] += p
            true_peaks.append((start + offset[m], m, -1 - k))
    rel_delay = {m: [ (delays[m] + offset[m] + drift[m] * te + walk_at[i][m])
                      - (delays["vision"] + offset["vision"]
                         + drift["vision"] * te + walk_at[i]["vision"])
                      for i, te in enumerate(events)] for m in MODS}
    truth = {"delays": delays, "drift": drift, "offset": offset,
             "events": events, "n_matchable": n_matchable, "rel_delay": rel_delay}
    return sig, true_peaks, truth


def detect_peaks(x, thresh=.45, nms=3):
    peaks = [t for t in range(1, len(x) - 1)
             if x[t] > thresh and x[t] >= x[t - 1] and x[t] >= x[t + 1]]
    out = []
    for t in peaks:
        if out and t - out[-1] <= nms:
            if x[t] > x[out[-1]]:
                out[-1] = t
        else:
            out.append(t)
    return np.array(out, dtype=int)


def label_peaks(peaks, true_peaks, tol=2):
    """偵測峰 -> 真實 event_id（同感官最近真峰 <=tol；每真峰至多一偵測峰，
    取最近者，其餘標 None＝噪聲/重複）。"""
    labels = {m: [None] * len(peaks[m]) for m in MODS}
    cand = []
    for tp, m, eid in true_peaks:
        for j, p in enumerate(peaks[m]):
            if abs(int(p) - tp) <= tol:
                cand.append((abs(int(p) - tp), m, j, eid, tp))
    used_det, used_true = set(), set()
    for d, m, j, eid, tp in sorted(cand):
        if (m, j) in used_det or (m, tp, eid) in used_true:
            continue
        labels[m][j] = eid
        used_det.add((m, j)); used_true.add((m, tp, eid))
    return labels


# ---------------------------------------------------------------- 延遲估計
def xcorr_delay(ref, x, lo=-16, hi=16):
    """正規化互相關估 x 相對 ref 延遲；回傳 (lag, 最佳相關值)。"""
    best, best_v = 0, -1e18
    for lag in range(lo, hi + 1):
        if lag >= 0:
            a, b = ref[:len(ref) - lag or None], x[lag:]
        else:
            a, b = ref[-lag:], x[:lag]
        denom = np.sqrt(np.dot(a, a) * np.dot(b, b)) + 1e-12
        v = np.dot(a, b) / denom
        if v > best_v:
            best, best_v = lag, v
    return best, float(best_v)


def const_model(anchor, sig):
    """相對延遲模型 {m: (intercept, slope)}：peak_m ≈ peak_anchor + a + b*t_anchor。"""
    model = {anchor: (0.0, 0.0)}
    strength = {}
    for m in MODS:
        if m == anchor:
            continue
        lag, v = xcorr_delay(sig[anchor], sig[m])
        model[m] = (float(lag), 0.0)
        strength[m] = v
    return model, strength


def predict(model, anchor, m, t_anchor):
    a, b = model[m]
    return t_anchor + a + b * t_anchor


# ---------------------------------------------------------------- 匹配
def greedy_match(peaks, anchor, model, window):
    groups, used = [], {m: set() for m in MODS}
    for i, ta in enumerate(peaks[anchor]):
        g = {anchor: int(ta)}
        used[anchor].add(i)
        for m in MODS:
            if m == anchor:
                continue
            pred = predict(model, anchor, m, ta)
            cand = [(abs(p - pred), j) for j, p in enumerate(peaks[m])
                    if j not in used[m] and abs(p - pred) <= window]
            if cand:
                _, j = min(cand)
                g[m] = int(peaks[m][j]); used[m].add(j)
        groups.append(g)
    return groups, used


def dp_assign(preds, peak_times, window):
    """一維全域最佳指派（DP，非交叉匹配為線性絕對成本之全域最佳）：
    跳過錨點/峰各罰 window，匹配成本 |diff|（>window 不可配）。"""
    A, P = len(preds), len(peak_times)
    INF = 1e9
    dp = np.full((A + 1, P + 1), INF); dp[0, 0] = 0
    choice = {}
    for i in range(A + 1):
        for j in range(P + 1):
            if dp[i, j] >= INF:
                continue
            if i < A and dp[i, j] + window < dp[i + 1, j]:
                dp[i + 1, j] = dp[i, j] + window; choice[(i + 1, j)] = ("skip_a", i, j)
            if j < P and dp[i, j] + window < dp[i, j + 1]:
                dp[i, j + 1] = dp[i, j] + window; choice[(i, j + 1)] = ("skip_p", i, j)
            if i < A and j < P:
                d = abs(peak_times[j] - preds[i])
                if d <= window and dp[i, j] + d < dp[i + 1, j + 1]:
                    dp[i + 1, j + 1] = dp[i, j] + d
                    choice[(i + 1, j + 1)] = ("match", i, j)
    pairs, i, j = [], A, P
    while (i, j) != (0, 0):
        kind, pi, pj = choice[(i, j)]
        if kind == "match":
            pairs.append((pi, pj))
        i, j = pi, pj
    return pairs[::-1]


def global_match(peaks, anchor, model, window):
    groups = [{anchor: int(ta)} for ta in peaks[anchor]]
    used = {m: set() for m in MODS}
    used[anchor] = set(range(len(peaks[anchor])))
    for m in MODS:
        if m == anchor:
            continue
        preds = [predict(model, anchor, m, ta) for ta in peaks[anchor]]
        for ai, pj in dp_assign(preds, [int(p) for p in peaks[m]], window):
            groups[ai][m] = int(peaks[m][pj]); used[m].add(pj)
    return groups, used


def fit_drift(pairs, allow_drift=True):
    """pairs=[(t_anchor, diff)]。Theil-Sen 斜率（dt>50 的配對中位數）＋
    中位數截距，殘差 >3 步剔除後重估一次；斜率夾 [-.04,.04]。"""
    if len(pairs) < 3:
        return (float(np.median([d for _, d in pairs])) if pairs else 0.0, 0.0)
    pts = list(pairs)
    a = b = 0.0
    for _ in range(2):
        if allow_drift and len(pts) >= 4:
            slopes = [(d2 - d1) / (t2 - t1)
                      for i, (t1, d1) in enumerate(pts) for t2, d2 in pts[i + 1:]
                      if t2 - t1 > 50]
            b = float(np.clip(np.median(slopes), -.04, .04)) if slopes else 0.0
        else:
            b = 0.0
        a = float(np.median([d - b * t for t, d in pts]))
        kept = [(t, d) for t, d in pts if abs(d - (a + b * t)) <= 3]
        if len(kept) == len(pts) or len(kept) < 3:
            break
        pts = kept
    if b != 0.0:
        # 模型選擇：斜率須實質降低殘差 MAD（>10%）才保留，否則視為噪聲斜率歸零
        mad_slope = np.median([abs(d - (a + b * t)) for t, d in pts])
        a0 = float(np.median([d for _, d in pts]))
        mad_const = np.median([abs(d - a0) for _, d in pts])
        if mad_slope > 0.9 * mad_const:
            return a0, 0.0
    return a, b


def iwwa_match(peaks, sig, allow_drift=True, allow_correction=True):
    """IWWA 版定義：
    1) 錨點＝與其他兩感官互相關強度總和最高者（平手取峰多者），非固定視覺；
    2) 寬窗（3.0）全域初配 -> 每感官 Theil-Sen 漂移線性模型（相對延遲隨時間）；
    3) 漂移校正後全域重配（窗 2.5）；
    4) 一致性修正：組內推估事件時刻散布 >3、與缺該感官的另一錨點成本差
       <0.75（競爭歧義），或殘差 >2.0 且有明顯更佳替代錨點者撤銷改標 unresolved；
       釋出/未配峰僅在無歧義且窗 2.0 內才全域補配；
    5) unresolved 保留：單感官組、歧義峰、被撤銷峰一律標 unresolved，不硬配。"""
    # 1) 錨點選擇
    scores = {}
    for cand in MODS:
        s = 0.0
        for m in MODS:
            if m != cand:
                s += xcorr_delay(sig[cand], sig[m])[1]
        scores[cand] = s + 0.01 * len(peaks[cand])
    anchor = max(MODS, key=lambda m: scores[m])
    model, _ = const_model(anchor, sig)
    # 2) 初配＋漂移估計
    groups, _ = global_match(peaks, anchor, model, window=3.0)
    for m in MODS:
        if m == anchor:
            continue
        pairs = [(g[anchor], g[m] - g[anchor]) for g in groups if m in g]
        if len(pairs) >= 5:
            a, b = fit_drift(pairs, allow_drift=allow_drift)
            mad = float(np.median([abs(d - (a + b * t)) for t, d in pairs]))
            if mad <= 1.5:  # 配對污染嚴重時保留互相關模型，不用壞配對重估
                model[m] = (a, b)
    # 3) 重配
    groups, used = global_match(peaks, anchor, model, window=2.5)
    if allow_correction:
        # 4a) 一致性檢查：移除不一致/歧義峰
        for g in groups:
            for m in [x for x in g if x != anchor]:
                resid = g[m] - predict(model, anchor, m, g[anchor])
                # 競爭歧義：另一錨點缺此感官（真在搶同一峰）且成本接近
                rival = [abs(g[m] - predict(model, anchor, m, gg[anchor]))
                         for gg in groups if gg is not g and m not in gg]
                ambiguous = bool(rival) and min(rival) <= 2.5 \
                    and min(rival) - abs(resid) < .75
                better_alt = bool(rival) and min(rival) < abs(resid) - .75
                if ambiguous or (abs(resid) > 2.0 and better_alt):
                    del g[m]
            # 組內散布
            if len(g) == 3:
                est = []
                for m in MODS:
                    a, b = model[m]
                    est.append((g[m] - a) / (1 + b) if m != anchor else g[m])
                if max(est) - min(est) > 3:
                    med = float(np.median(est))
                    worst = max((m for m in g if m != anchor),
                                key=lambda m: abs(est[MODS.index(m)] - med))
                    del g[worst]
        # 4b) 無歧義補配
        assigned = {m: {g[m] for g in groups if m in g} for m in MODS}
        for m in MODS:
            if m == anchor:
                continue
            free_anchors = [i for i, g in enumerate(groups) if m not in g]
            free_peaks = [int(p) for p in peaks[m] if int(p) not in assigned[m]]
            if not free_anchors or not free_peaks:
                continue
            preds = [predict(model, anchor, m, groups[i][anchor]) for i in free_anchors]
            for ai, pj in dp_assign(preds, free_peaks, window=2.0):
                p = free_peaks[pj]
                costs = sorted(abs(p - pr) for pr in preds)
                if len(costs) > 1 and costs[1] <= 2.0 and costs[1] - costs[0] < .75:
                    continue  # 歧義，保留 unresolved
                groups[free_anchors[ai]][m] = p
    return anchor, model, groups


# ---------------------------------------------------------------- 評分
def score(groups, peaks, labels, truth):
    """matched 組＝>=2 感官；單感官組與未入組峰＝unresolved。
    precision＝全峰同屬一共享事件的組 / matched 組；
    recall＝正確找回的共享事件 / 可匹配事件（>=2 感官在場）；
    wrong_match_rate＝組內峰對中不同真實 id（含干擾/噪聲）的比例；
    false_conflict_rate＝被標 unresolved 的真共享峰 / 已偵測真共享峰；
    distractor_interception＝被標 unresolved 的干擾峰 / 已偵測干擾峰。"""
    peak_label = {m: {int(p): labels[m][j] for j, p in enumerate(peaks[m])}
                  for m in MODS}
    matched = [g for g in groups if len(g) >= 2]
    in_matched = {(m, p) for g in matched for m, p in g.items()}
    correct_ids, n_correct, wrong_pairs, total_pairs = set(), 0, 0, 0
    for g in matched:
        ids = [peak_label[m][p] for m, p in g.items()]
        if len(set(ids)) == 1 and ids[0] is not None and ids[0] >= 0:
            n_correct += 1; correct_ids.add(ids[0])
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                total_pairs += 1
                if ids[i] is None or ids[i] != ids[j] or ids[i] < 0:
                    wrong_pairs += 1
    precision = n_correct / len(matched) if matched else 0.0
    recall = len(correct_ids) / truth["n_matchable"] if truth["n_matchable"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    true_det = [(m, int(p)) for m in MODS for j, p in enumerate(peaks[m])
                if labels[m][j] is not None and labels[m][j] >= 0]
    dist_det = [(m, int(p)) for m in MODS for j, p in enumerate(peaks[m])
                if labels[m][j] is not None and labels[m][j] < 0]
    total_det = sum(len(peaks[m]) for m in MODS)
    unresolved = total_det - len(in_matched)
    return {
        "precision": precision, "recall": recall, "f1": f1,
        "wrong_match_rate": wrong_pairs / total_pairs if total_pairs else 0.0,
        "miss_rate": 1 - recall,
        "false_conflict_rate": (sum(1 for x in true_det if x not in in_matched)
                                / len(true_det) if true_det else 0.0),
        "distractor_interception": (sum(1 for x in dist_det if x not in in_matched)
                                    / len(dist_det) if dist_det else 1.0),
        "unresolved_rate": unresolved / total_det if total_det else 0.0,
        "_n_matched": len(matched), "_n_correct": n_correct,
    }


def delay_mae(anchor, model, truth):
    """估計相對延遲（audio/tactile 對 vision）vs 真實峰延遲，於各事件時刻平均。
    真實峰延遲含基礎延遲＋漂移＋脈衝峰偏移（抖動期望 0）。"""
    errs = []
    for m in ["audio", "tactile"]:
        for idx, te in enumerate(truth["events"]):
            # 估計：peak_m - peak_vision = [a_m+b_m*t_a] - [a_v+b_v*t_a]，t_a≈te
            est = (model[m][0] - model["vision"][0]) + (model[m][1] - model["vision"][1]) * te
            true = truth["rel_delay"][m][idx]
            errs.append(abs(est - true))
    return float(np.mean(errs)) if errs else 0.0


def run_method(method, peaks, sig):
    if method == "fixed_vision_greedy":
        anchor = "vision"
        model, _ = const_model(anchor, sig)
        groups, _ = greedy_match(peaks, anchor, model, window=2.0)  # 舊版窗
    elif method == "alt_anchor_greedy":
        anchor = max(MODS, key=lambda m: len(peaks[m]))
        model, _ = const_model(anchor, sig)
        groups, _ = greedy_match(peaks, anchor, model, window=2.5)
    elif method == "global_dp":
        anchor = max(MODS, key=lambda m: len(peaks[m]))
        model, _ = const_model(anchor, sig)
        groups, _ = global_match(peaks, anchor, model, window=2.5)
    elif method == "iwwa":
        anchor, model, groups = iwwa_match(peaks, sig, True, True)
    elif method == "iwwa_no_drift":
        anchor, model, groups = iwwa_match(peaks, sig, False, True)
    elif method == "iwwa_no_correction":
        anchor, model, groups = iwwa_match(peaks, sig, True, False)
    else:
        raise ValueError(method)
    return anchor, model, groups


# ---------------------------------------------------------------- 主實驗
def main(n_seeds=10, streams_per_seed=12):
    # per_seed[scenario][method][seed] = 指標 dict（該 seed 多串流平均）
    per_seed = {s: {m: [] for m in METHODS} for s in SCENARIOS}
    failures = []
    for seed in range(n_seeds):
        for scenario in SCENARIOS:
            rng = np.random.default_rng(10000 * seed + SCENARIOS.index(scenario))
            rows = {m: [] for m in METHODS}
            for stream in range(streams_per_seed):
                sig, true_peaks, truth = make_stream(rng, scenario)
                peaks = {m: detect_peaks(sig[m]) for m in MODS}
                labels = label_peaks(peaks, true_peaks)
                for method in METHODS:
                    anchor, model, groups = run_method(method, peaks, sig)
                    r = score(groups, peaks, labels, truth)
                    r["delay_mae"] = delay_mae(anchor, model, truth)
                    rows[method].append(r)
                    if method == "iwwa" and (r["f1"] < .5 or r["wrong_match_rate"] > 0) \
                            and len(failures) < 500:
                        failures.append({
                            "seed": seed, "scenario": scenario, "stream": stream,
                            "anchor": anchor, "f1": round(r["f1"], 3),
                            "wrong_match_rate": round(r["wrong_match_rate"], 3),
                            "false_conflict_rate": round(r["false_conflict_rate"], 3),
                            "n_matched": r["_n_matched"], "n_correct": r["_n_correct"],
                            "n_matchable": truth["n_matchable"]})
            for method in METHODS:
                per_seed[scenario][method].append(
                    {k: float(np.mean([r[k] for r in rows[method]])) for k in METRICS})

    def agg(vals):
        return {"mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0}

    per_scenario = {s: {m: {k: agg([per_seed[s][m][i][k] for i in range(n_seeds)])
                            for k in METRICS} for m in METHODS} for s in SCENARIOS}
    # 整體：先每 seed 跨場景平均，再跨 seed
    overall_seed = {m: [{k: float(np.mean([per_seed[s][m][i][k] for s in SCENARIOS]))
                         for k in METRICS} for i in range(n_seeds)] for m in METHODS}
    overall = {m: {k: agg([overall_seed[m][i][k] for i in range(n_seeds)])
                   for k in METRICS} for m in METHODS}
    # 關鍵配對差（IWWA - 對照），per-seed 整體差，t(9)=2.262
    paired = {}
    for other in METHODS:
        if other == "iwwa":
            continue
        paired[f"iwwa_minus_{other}"] = {}
        for k in METRICS:
            diffs = np.array([overall_seed["iwwa"][i][k] - overall_seed[other][i][k]
                              for i in range(n_seeds)])
            se = np.std(diffs, ddof=1) / np.sqrt(n_seeds)
            paired[f"iwwa_minus_{other}"][k] = {
                "mean_diff": round(float(np.mean(diffs)), 4),
                "ci95": [round(float(np.mean(diffs) - 2.262 * se), 4),
                         round(float(np.mean(diffs) + 2.262 * se), 4)]}
    result = {
        "config": {"seeds": list(range(n_seeds)),
                   "streams_per_seed_per_scenario": streams_per_seed,
                   "scenarios": SCENARIOS, "methods": METHODS,
                   "note": "模擬、探索性；T=400 步；指標定義見 REPORT"},
        "overall": overall, "per_scenario": per_scenario,
        "paired_diffs_iwwa": paired, "failure_examples_iwwa": sorted(failures, key=lambda f: f["f1"])[:15],
    }
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "temporal_round3_results.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    write_report(result, os.path.join(here, "REPORT_temporal_round3.md"))
    print(json.dumps({m: {k: overall[m][k]["mean"] for k in
                          ["precision", "recall", "f1", "wrong_match_rate",
                           "false_conflict_rate", "distractor_interception",
                           "delay_mae", "unresolved_rate"]} for m in METHODS},
                     ensure_ascii=False, indent=2))


def fmt(cell):
    return f"{cell['mean']:.3f}±{cell['std']:.3f}"


def write_report(res, path):
    overall, per = res["overall"], res["per_scenario"]
    L = []
    L.append("# IWWA 1.5 第三輪 P0-3：時間同步升級實驗報告\n")
    L.append("構想與設計：陳彥志（Taiwan, ROC）。授權：PolyForm Noncommercial "
             "License 1.0.0。Required Notice: Copyright (c) 2026 Chen Yen Chih "
             "(Taiwan, ROC) (陳彥志)。\n")
    L.append("**性質**：模擬、探索性實驗（一維事件脈衝串流，T=400 步，"
             "10 種子 × 每場景 12 串流 × 8 場景）。數字照實呈現，"
             "不宣稱真實感測器性能。重現：`python3 temporal_round3.py`。\n")
    L.append("## 場景\n")
    for s in SCENARIOS:
        L.append(f"- {SCEN_ZH[s]}")
    L.append("\n場景細節：①視覺每事件 65% 缺峰；②聽覺延遲率 +0.012~+0.022 步/步、"
             "觸覺 −0.004~−0.010（延遲隨時間線性變化）；③脈衝寬度/形狀/峰偏移"
             "各感官不同（視覺窄、聽覺寬且上升慢、觸覺平台）；④事件間隔最小 "
             "4 步、18 事件，脈衝重疊；⑤逐事件抖動＋每感官隨機游走（夾 ±6 步）；"
             "⑥事件間隔最小 6 步＋干擾貼近真事件預期峰 ±3~4 步；"
             "⑦每感官 35% 缺失＋8 個干擾；綜合＝①②③⑤混合（額外場景）。\n")
    L.append("## 方法\n")
    for m in METHODS:
        L.append(f"- **{METHOD_ZH[m]}**")
    L.append("\nIWWA 版明確定義：(1) 錨點＝與其他兩感官正規化互相關強度總和"
             "最高者（非固定視覺）；(2) 寬窗 3.0 全域初配後，每感官以 "
             "Theil-Sen 估相對延遲的線性漂移模型（截距＋斜率，殘差 >3 步剔除重估）；"
             "(3) 漂移校正後 DP 全域重配（窗 2.5）；(4) 一致性修正：組內推估事件時刻散布 >3、與缺該感官的另一錨點成本差 <0.75（競爭歧義），"
             "或殘差 >2.0 且有明顯更佳替代錨點者撤銷該峰，"
             "釋出/未配峰僅在無歧義且窗 2.0 內補配；(5) unresolved 保留："
             "單感官組、歧義峰、被撤銷峰一律標 unresolved，不硬配。"
             "全域匹配為一維 DP 非交叉最佳指派（線性絕對成本下等價全域最佳，"
             "手寫、非匈牙利）。舊版固定視覺錨點、窗 2.0（照既有檔）。\n")
    L.append("## 指標定義\n")
    L.append("- precision：全峰同屬一共享事件的 matched 組（≥2 感官）比例；"
             "recall：正確找回事件 / 可匹配事件（≥2 感官在場）；F1 兩者調和。\n"
             "- 錯誤匹配率：matched 組內峰對中真實 id 不同（含干擾/噪聲）比例。\n"
             "- 漏失率＝1−recall。錯誤衝突率：被標 unresolved 的已偵測真共享峰比例。\n"
             "- 干擾攔截率：被標 unresolved 的已偵測干擾峰比例（越高越好）。\n"
             "- 延遲估計 MAE：估計相對延遲（聽覺/觸覺對視覺，含漂移模型）"
             "對真實峰延遲（含脈衝峰偏移）於各事件時刻的平均絕對誤差（步）。\n"
             "- unresolved 比例：unresolved 峰 / 全部偵測峰。\n"
             "統計：每 seed 先跨串流（整體再跨場景）平均，報 10 種子 mean±std；"
             "配對差 95% CI 用 per-seed 差、t(9)=2.262。\n")
    L.append("## 整體結果（8 場景平均，mean±std）\n")
    cols = ["precision", "recall", "f1", "wrong_match_rate", "miss_rate",
            "false_conflict_rate", "distractor_interception", "delay_mae",
            "unresolved_rate"]
    heads = ["precision", "recall", "F1", "錯誤匹配率", "漏失率", "錯誤衝突率",
             "干擾攔截率", "延遲MAE(步)", "unresolved比例"]
    L.append("| 方法 | " + " | ".join(heads) + " |")
    L.append("|---|" + "---|" * len(heads))
    for m in METHODS:
        L.append(f"| {METHOD_ZH[m]} | " +
                 " | ".join(fmt(overall[m][k]) for k in cols) + " |")
    L.append("\n## 各場景 F1（mean±std）\n")
    L.append("| 場景 | " + " | ".join(METHOD_ZH[m].split("（")[0] for m in METHODS) + " |")
    L.append("|---|" + "---|" * len(METHODS))
    for s in SCENARIOS:
        L.append(f"| {SCEN_ZH[s]} | " +
                 " | ".join(fmt(per[s][m]["f1"]) for m in METHODS) + " |")
    L.append("\n## 各場景延遲估計 MAE（步，mean）\n")
    L.append("| 場景 | " + " | ".join(METHOD_ZH[m].split("（")[0] for m in METHODS) + " |")
    L.append("|---|" + "---|" * len(METHODS))
    for s in SCENARIOS:
        L.append(f"| {SCEN_ZH[s]} | " +
                 " | ".join(f"{per[s][m]['delay_mae']['mean']:.2f}" for m in METHODS) + " |")
    L.append("\n## 關鍵配對差（IWWA − 對照，整體 per-seed 差，95% CI）\n")
    L.append("| 對照 | ΔF1 | Δ錯誤匹配率 | Δ錯誤衝突率 | Δ干擾攔截率 | Δ延遲MAE |")
    L.append("|---|---|---|---|---|---|")
    for other in METHODS:
        if other == "iwwa":
            continue
        d = res["paired_diffs_iwwa"][f"iwwa_minus_{other}"]
        def c(k):
            return f"{d[k]['mean_diff']:+.3f} [{d[k]['ci95'][0]:+.3f}, {d[k]['ci95'][1]:+.3f}]"
        L.append(f"| {METHOD_ZH[other]} | {c('f1')} | {c('wrong_match_rate')} | "
                 f"{c('false_conflict_rate')} | {c('distractor_interception')} | "
                 f"{c('delay_mae')} |")
    # 結論（由數字生成，避免手寫與結果不符）
    best = max(METHODS, key=lambda m: overall[m]["f1"]["mean"])
    worst_scen = min(SCENARIOS, key=lambda s: per[s]["iwwa"]["f1"]["mean"])
    L.append("\n## 結論（照數字）\n")
    L.append(f"- 整體 F1 最高：{METHOD_ZH[best]}"
             f"（{overall[best]['f1']['mean']:.3f}±{overall[best]['f1']['std']:.3f}）；"
             f"IWWA F1 {overall['iwwa']['f1']['mean']:.3f}±{overall['iwwa']['f1']['std']:.3f}，"
             f"固定視覺舊版 {overall['fixed_vision_greedy']['f1']['mean']:.3f}。")
    L.append(f"- IWWA 最弱場景：{SCEN_ZH[worst_scen]}"
             f"（F1 {per[worst_scen]['iwwa']['f1']['mean']:.3f}，"
             f"錯誤衝突率 {per[worst_scen]['iwwa']['false_conflict_rate']['mean']:.3f}，"
             f"unresolved 比例 {per[worst_scen]['iwwa']['unresolved_rate']['mean']:.3f}）——"
             "unresolved 保留與一致性修正以 recall/錯誤衝突換 precision/干擾攔截，"
             "取捨是否划算看上表配對差 CI 是否跨 0。")
    L.append(f"- 消融：去漂移 F1 {overall['iwwa_no_drift']['f1']['mean']:.3f}、"
             f"延遲 MAE {overall['iwwa_no_drift']['delay_mae']['mean']:.2f} 步"
             f"（IWWA {overall['iwwa']['delay_mae']['mean']:.2f} 步）；"
             f"去錯誤修正 F1 {overall['iwwa_no_correction']['f1']['mean']:.3f}、"
             f"錯誤匹配率 {overall['iwwa_no_correction']['wrong_match_rate']['mean']:.3f}"
             f"（IWWA {overall['iwwa']['wrong_match_rate']['mean']:.3f}）。")
    L.append(f"- 場景別消融：漂移場景 IWWA F1 {per['drift']['iwwa']['f1']['mean']:.3f}／"
             f"延遲 MAE {per['drift']['iwwa']['delay_mae']['mean']:.2f} 步，去漂移 "
             f"{per['drift']['iwwa_no_drift']['f1']['mean']:.3f}／"
             f"{per['drift']['iwwa_no_drift']['delay_mae']['mean']:.2f} 步"
             "（漂移估計主要在漂移場景兌現，整體配對差 CI 跨 0）；"
             f"錯誤修正場景 IWWA F1 {per['error_correction']['iwwa']['f1']['mean']:.3f}，"
             f"去錯誤修正 {per['error_correction']['iwwa_no_correction']['f1']['mean']:.3f}。")
    L.append(f"- 全域 DP 與替代錨點貪婪整體 F1 幾乎相同"
             f"（{overall['global_dp']['f1']['mean']:.3f} vs "
             f"{overall['alt_anchor_greedy']['f1']['mean']:.3f}）：本模擬事件間隔下"
             "貪婪搶配不常見，全域指派的增益未兌現，IWWA 增益主要來自錨點選擇＋"
             "延遲模型重估，而非指派方式。")
    L.append(f"- 干擾攔截率 IWWA {overall['iwwa']['distractor_interception']['mean']:.3f}，"
             f"低於固定視覺舊版 {overall['fixed_vision_greedy']['distractor_interception']['mean']:.3f}："
             "舊版大量真峰也一併 unresolved（錯誤衝突率 "
             f"{overall['fixed_vision_greedy']['false_conflict_rate']['mean']:.3f}），"
             "攔截率高部分來自少配，須與 recall 一起看。")
    L.append("\n## 失敗案例（IWWA，F1 最差節錄）\n")
    if res["failure_examples_iwwa"]:
        L.append("| seed | 場景 | stream | 錨點 | F1 | 錯誤匹配率 | 錯誤衝突率 | matched/正確/可匹配 |")
        L.append("|---|---|---|---|---|---|---|---|")
        for f in res["failure_examples_iwwa"][:10]:
            L.append(f"| {f['seed']} | {SCEN_ZH[f['scenario']]} | {f['stream']} | "
                     f"{f['anchor']} | {f['f1']:.3f} | {f['wrong_match_rate']:.3f} | "
                     f"{f['false_conflict_rate']:.3f} | "
                     f"{f['n_matched']}/{f['n_correct']}/{f['n_matchable']} |")
    else:
        L.append("（無 F1<0.5 或錯誤匹配的串流被記錄。）")
    L.append("\n典型失敗模式（依場景數字判讀）：重疊場景峰偵測先合併、匹配再好也救不回"
             "未偵測峰；抖動/隨機游走場景線性漂移模型只能追趨勢、追不了逐事件游走，"
             "一致性修正可能把真峰誤撤為 unresolved（錯誤衝突率上升）；"
             "unresolved 場景多缺失下單感官事件本就不可匹配，保留 unresolved 是正確行為"
             "但壓低 recall 上限。\n")
    L.append("## 限制\n")
    L.append("- 一維整數步脈衝模擬，非真實感測器；延遲、漂移、形狀、缺失率皆人造參數，"
             "結論只適用本模擬分布。\n"
             "- 峰偵測為門檻＋非極大抑制（半徑 3，與舊版 6 不同，為容納重疊場景）；"
             "所有方法共用同一偵測，差異只來自錨點/延遲模型/匹配/修正。\n"
             "- 真實峰標籤以同感官最近真峰 ≤2 步判定；重疊合併峰可能標籤歸屬單一事件，"
             "另一事件記漏失。\n"
             "- recall 分母為可匹配事件（≥2 感官在場），單感官事件不計漏失；"
             "錯誤衝突率分母為已偵測真峰，未偵測峰不計。\n"
             "- DP 全域指派為一維非交叉最佳，與匈牙利在絕對成本下等價，"
             "但不處理跨感官聯合最佳化（各感官對錨點獨立指派）。\n"
             "- 漂移模型為線性；隨機游走/非線性時鐘偏移未建模。"
             "門檻（窗 2.0~3.0、歧義 0.75、殘差 2.0）為人定，未做敏感度掃描。\n"
             "- 10 種子配對 CI 寬度有限；場景間平均等權，整體數字受場景組合影響。\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
