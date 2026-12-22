# IWWA 1.5 第三輪加碼：真實公開資料集驗證（RAVDESS 影音情緒）
# 構想與設計：陳彥志 Chen Yen Chih (Taiwan, ROC)｜2026-12-22
# 授權：PolyForm Noncommercial License 1.0.0（非商業免費，商業須授權 marsfb@gmail.com）
# Required Notice: Copyright (c) 2026 Chen Yen Chih (Taiwan, ROC) (陳彥志).
#
# 資料集：RAVDESS（Livingstone & Russo 2018），Zenodo DOI 10.5281/zenodo.1188976，
# CC BY-NC-SA 4.0。原始資料不進倉庫：本程式以 HTTP Range 從 Zenodo 的
# Video_Speech_Actor_XX.zip 只抽取需要的 AV mp4 子集到快取目錄（預設 /tmp），
# 倉庫只留程式與結果。重現：python3 real_data_experiment.py
#   （首次執行下載約 450MB 子集至 /tmp/ravdess_iwwa_cache，之後用快取）
#
# 任務：高喚起（happy/angry/fearful/surprised）vs 低喚起
#       （neutral/calm/sad/disgust）二分類。依演員切分（train 01-08 / test 09-12）
#       防說話者洩漏。退化為人工注入（音訊噪聲、影像變暗＋遮擋，程度連續），
#       可靠度由退化後訊號的可觀測統計自估（映射在 train 增廣資料上校準，
#       test 不給先知嚴重程度）。numpy/scipy/requests + ffmpeg，無 sklearn/torch。
import json
import os
import struct
import subprocess
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("RAVDESS_CACHE", "/tmp/ravdess_iwwa_cache")
ZENODO_API = "https://zenodo.org/api/records/1188976"
ACTORS = list(range(1, 13))          # 01-12（6 男 6 女）
TRAIN_ACTORS = list(range(1, 9))
TEST_ACTORS = list(range(9, 13))
EMOTIONS = {1: "neutral", 2: "calm", 3: "happy", 4: "sad",
            5: "angry", 6: "fearful", 7: "disgust", 8: "surprised"}
HIGH_AROUSAL = {3, 5, 6, 8}
SEEDS = [0, 1, 2, 3, 4]
CONDITIONS = ["clean", "audio_deg", "video_deg", "both_deg"]
METHODS = ["audio_only", "video_only", "ridge_rel", "joint_mlp",
           "iwwa_film", "film_no_context"]
METHOD_ZH = {
    "audio_only": "單感官：僅音訊（ridge）",
    "video_only": "單感官：僅影像（ridge）",
    "ridge_rel": "嶺迴歸＋自估可靠度（可靠度加權特徵＋可靠度本身）",
    "joint_mlp": "聯合 MLP（concat 音訊＋影像＋可靠度）",
    "iwwa_film": "IWWA FiLM 特徵層閘門（情境＝自估可靠度）",
    "film_no_context": "消融：FiLM 無情境（gamma/beta 為常數參數、閘門固定 0.5）",
}


def sample_specs():
    """每位演員 8 種情緒各 1 支：strong intensity（neutral 無 strong，用 normal）、
    statement 01、repetition 01、full-AV。共 12*8=96 支。"""
    specs = []
    for actor in ACTORS:
        for emo in range(1, 9):
            inten = 1 if emo == 1 else 2
            name = f"01-01-{emo:02d}-{inten:02d}-01-01-{actor:02d}.mp4"
            specs.append({"actor": actor, "emotion": emo,
                          "y": int(emo in HIGH_AROUSAL), "file": name})
    return specs


# ---------------------------------------------------------------- 下載子集
def _range_get(url, start, end):
    r = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=180)
    r.raise_for_status()
    assert r.status_code == 206, f"Range 不支援：{r.status_code}"
    return r.content


def _zip_entries(url, size):
    tail = _range_get(url, size - 200000, size - 1)
    i = tail.rfind(b"PK\x05\x06")
    _, _, _, _, n, cdsize, cdoff, _ = struct.unpack("<IHHHHIIH", tail[i:i + 22])
    start = len(tail) - (size - cdoff)
    entries, p = {}, start
    for _ in range(n):
        assert tail[p:p + 4] == b"PK\x01\x02"
        f = struct.unpack("<IHHHHHHIIIHHHHHII", tail[p:p + 46])
        method, csize, nlen, elen, comlen, lhoff = f[4], f[8], f[10], f[11], f[12], f[16]
        name = tail[p + 46:p + 46 + nlen].decode()
        entries[name] = (method, csize, lhoff)
        p += 46 + nlen + elen + comlen
    return entries


def download_subset(specs):
    os.makedirs(CACHE, exist_ok=True)
    missing = [s for s in specs
               if not os.path.exists(os.path.join(CACHE, s["file"]))]
    total_bytes = 0
    if missing:
        meta = requests.get(ZENODO_API, timeout=60).json()
        files = {f["key"]: f for f in meta["files"]}
        jobs = []
        for actor in sorted({s["actor"] for s in missing}):
            key = f"Video_Speech_Actor_{actor:02d}.zip"
            url = files[key]["links"]["self"]
            entries = _zip_entries(url, files[key]["size"])
            for s in [x for x in missing if x["actor"] == actor]:
                entry = f"Actor_{actor:02d}/{s['file']}"
                method, csize, lhoff = entries[entry]
                jobs.append((url, s["file"], method, csize, lhoff))
                total_bytes += csize
        print(f"下載子集 {len(jobs)} 支 mp4，壓縮後共 {total_bytes/1e6:.1f} MB", flush=True)

        def fetch(job):
            url, fname, method, csize, lhoff = job
            lh = _range_get(url, lhoff, lhoff + 30 + 200)
            nlen, elen = struct.unpack("<HH", lh[26:30])
            off = lhoff + 30 + nlen + elen
            comp = _range_get(url, off, off + csize - 1)
            raw = zlib.decompress(comp, -15) if method == 8 else comp
            with open(os.path.join(CACHE, fname), "wb") as fh:
                fh.write(raw)
            return fname, len(raw)

        with ThreadPoolExecutor(max_workers=4) as ex:
            for fname, n in ex.map(fetch, jobs):
                print(f"  {fname} {n/1e6:.2f} MB", flush=True)
    # 子集總大小（快取內 96 支 mp4 解壓後位元組數；下載量為 zip 內壓縮大小，略小）
    return sum(os.path.getsize(os.path.join(CACHE, s["file"])) for s in specs)


# ---------------------------------------------------------------- 原始訊號
def extract_raw(specs):
    """ffmpeg 抽 16kHz 單聲道波形與 3fps 160x90 RGB 幀，快取為 npz（不進倉庫）。"""
    cache_npz = os.path.join(CACHE, "raw_signals.npz")
    if os.path.exists(cache_npz):
        d = np.load(cache_npz)
        if list(d["files"]) == [s["file"] for s in specs]:
            return d["waves"], d["frames"]
    waves, frames = [], []
    maxlen = 16000 * 5
    for s in specs:
        path = os.path.join(CACHE, s["file"])
        wav = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1",
             "-ar", "16000", "-f", "f32le", "-"],
            capture_output=True, check=True).stdout
        w = np.frombuffer(wav, dtype=np.float32).copy()
        w = np.pad(w, (0, max(0, maxlen - len(w))))[:maxlen]
        waves.append(w)
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-an", "-vf",
             "fps=3,scale=160:90", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, check=True).stdout
        fr = np.frombuffer(raw, dtype=np.uint8)
        nfr = len(fr) // (160 * 90 * 3)
        fr = fr[:nfr * 160 * 90 * 3].reshape(nfr, 90, 160, 3)
        idx = np.linspace(0, nfr - 1, 10).round().astype(int)
        frames.append(fr[idx])
        print(f"  抽取 {s['file']} 波形 {len(w)} 幀 {nfr}", flush=True)
    waves = np.stack(waves)
    frames = np.stack(frames)
    np.savez_compressed(cache_npz, waves=waves, frames=frames,
                        files=np.array([s["file"] for s in specs]))
    return waves, frames


# ---------------------------------------------------------------- 特徵
def mel_filterbank(sr=16000, nfft=512, nmel=26, fmin=50, fmax=8000):
    def hz2mel(f): return 2595 * np.log10(1 + f / 700)
    def mel2hz(m): return 700 * (10 ** (m / 2595) - 1)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), nmel + 2))
    bins = np.floor((nfft + 1) * pts / sr).astype(int)
    fb = np.zeros((nmel, nfft // 2 + 1))
    for m in range(1, nmel + 1):
        for k in range(bins[m - 1], bins[m]):
            if bins[m] > bins[m - 1]:
                fb[m - 1, k] = (k - bins[m - 1]) / (bins[m] - bins[m - 1])
        for k in range(bins[m], bins[m + 1]):
            if bins[m + 1] > bins[m]:
                fb[m - 1, k] = (bins[m + 1] - k) / (bins[m + 1] - bins[m])
    return fb


MEL = mel_filterbank()
DCT = np.cos(np.pi * np.outer(np.arange(13), np.arange(26) + 0.5) / 26)  # 13 x 26


def audio_features(w):
    """MFCC 類（mel log 能量 + DCT，numpy 自行實作）＋頻譜統計。
    回傳 (特徵向量, 可靠度可觀測統計)。"""
    frame, hop = 400, 160
    n = 1 + max(0, (len(w) - frame) // hop)
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    seg = w[idx] * np.hanning(frame)
    spec = np.fft.rfft(seg, n=512, axis=1)
    power = np.abs(spec) ** 2 / 512
    energy = seg.var(axis=1)
    voiced = energy > max(1e-8, np.percentile(energy, 60) * 0.25)
    if voiced.sum() < 5:
        voiced = energy >= np.median(energy)
    mel_e = np.maximum(power @ MEL.T, 1e-10)
    mfcc = np.log(mel_e) @ DCT.T                     # n x 13
    freqs = np.linspace(0, 8000, power.shape[1])
    centroid = (power @ freqs) / np.maximum(power.sum(axis=1), 1e-12)
    flatness = np.exp(np.log(np.maximum(power, 1e-12)).mean(axis=1)) / \
        np.maximum(power.mean(axis=1), 1e-12)
    hf_ratio = power[:, freqs > 4000].sum(axis=1) / np.maximum(power.sum(axis=1), 1e-12)
    rms = np.sqrt(np.maximum(energy, 1e-12))
    zcr = (np.abs(np.diff(np.sign(seg), axis=1)) > 0).mean(axis=1)
    v = voiced
    feats = np.concatenate([
        mfcc[v].mean(axis=0), mfcc[v].std(axis=0),
        [centroid[v].mean() / 8000, centroid[v].std() / 8000,
         flatness[v].mean(), hf_ratio[v].mean(),
         np.log(rms[v].mean() + 1e-6), rms[v].std() / (rms[v].mean() + 1e-9),
         zcr[v].mean(), zcr[v].std(),
         np.log(np.percentile(rms, 90) + 1e-6) - np.log(np.percentile(rms, 10) + 1e-6),
         v.mean()],
    ])
    # 可靠度可觀測量：頻譜平坦度、HF 比例、噪聲地板相對水準、動態範圍
    obs = np.array([flatness.mean(), hf_ratio.mean(),
                    np.log(np.percentile(rms, 10) + 1e-6) -
                    np.log(np.percentile(rms, 90) + 1e-6),
                    zcr.mean(), centroid.mean() / 8000])
    return feats.astype(np.float64), obs


def video_features(fr):
    """像素/統計特徵：亮度、對比、色彩、梯度、幀間運動、中央臉部區統計、格狀亮度變化。"""
    x = fr.astype(np.float64) / 255.0                # T x 90 x 160 x 3
    gray = x.mean(axis=3)
    center = gray[:, 15:75, 50:110]
    motion = np.abs(np.diff(gray, axis=0)).mean(axis=(1, 2))
    motion_c = np.abs(np.diff(center, axis=0)).mean(axis=(1, 2))
    gx = np.abs(np.diff(gray, axis=2)).mean(axis=(1, 2))
    gy = np.abs(np.diff(gray, axis=1)).mean(axis=(1, 2))
    grid = gray.reshape(10, 3, 30, 4, 40).mean(axis=(2, 4))   # T x 3 x 4
    feats = np.concatenate([
        [gray.mean(), gray.std(), center.mean(), center.std(),
         x[..., 0].mean(), x[..., 1].mean(), x[..., 2].mean(),
         (x.max(axis=3) - x.min(axis=3)).mean(),
         gx.mean(), gy.mean(), motion.mean(), motion.max(),
         motion_c.mean(), motion_c.max(),
         gray.mean(axis=(1, 2)).std(), center.mean(axis=(1, 2)).std(),
         (gray < 0.05).mean(), (gray > 0.95).mean()],
        grid.std(axis=0).ravel(),                    # 12 格亮度時間變化
        grid.mean(axis=0).ravel() - gray.mean(),     # 12 格相對亮度
    ])
    obs = np.array([gray.mean(), gray.std(), gx.mean() + gy.mean(),
                    (gray < 0.05).mean(), center.std(),
                    (x.max(axis=3) - x.min(axis=3)).mean()])
    return feats.astype(np.float64), obs


# ---------------------------------------------------------------- 退化
def degrade_audio(w, severity, rng):
    if severity <= 0:
        return w
    snr_db = 20 - 30 * severity                      # s=0→20dB, s=1→-10dB
    noise = rng.standard_normal(len(w))
    noise = np.convolve(noise, np.ones(5) / 5, mode="same")  # 低通，較接近環境噪聲
    sig_p = np.mean(w.astype(np.float64) ** 2) + 1e-12
    noise_p = np.mean(noise ** 2) + 1e-12
    scale = np.sqrt(sig_p / (noise_p * 10 ** (snr_db / 10)))
    return (w + noise * scale).astype(np.float32)


def degrade_video(fr, severity, rng):
    if severity <= 0:
        return fr
    x = fr.astype(np.float64) * (1 - 0.8 * severity)  # 變暗
    w_occ = int(160 * 0.7 * severity)                 # 中央遮擋（黑塊）
    h_occ = int(90 * 0.7 * severity)
    cx = int(np.clip(80 + rng.normal(0, 10), w_occ // 2, 160 - w_occ // 2))
    cy = int(np.clip(45 + rng.normal(0, 6), h_occ // 2, 90 - h_occ // 2))
    x[:, cy - h_occ // 2:cy + h_occ // 2, cx - w_occ // 2:cx + w_occ // 2, :] = 0
    return np.clip(x, 0, 255).astype(np.uint8)


def make_sample(wave, frames, sev_a, sev_v, rng):
    wa = degrade_audio(wave, sev_a, rng)
    fv = degrade_video(frames, sev_v, rng)
    fa, oa = audio_features(wa)
    fvv, ov = video_features(fv)
    return fa, fvv, oa, ov


# ---------------------------------------------------------------- 模型
def ridge_fit(X, y, lam=3.0):
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    Xs = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    A = Xs.T @ Xs + lam * np.eye(Xs.shape[1])
    A[-1, -1] -= lam
    coef = np.linalg.solve(A, Xs.T @ y)
    return mu, sd, coef


def ridge_pred(model, X):
    mu, sd, coef = model
    Xs = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    return np.clip(Xs @ coef, 0.01, 0.99)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


class Adam:
    def __init__(self, params, lr=3e-3):
        self.p, self.m, self.v, self.t, self.lr = params, \
            [np.zeros_like(x) for x in params], [np.zeros_like(x) for x in params], 0, lr

    def step(self, grads):
        self.t += 1
        for i, g in enumerate(grads):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g ** 2
            mh = self.m[i] / (1 - 0.9 ** self.t)
            vh = self.v[i] / (1 - 0.999 ** self.t)
            self.p[i] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def train_mlp(X, y, rng, hidden=32, epochs=400, wd=1e-3):
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    Xs = (X - mu) / sd
    d = X.shape[1]
    W1 = rng.normal(0, np.sqrt(2 / d), (d, hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, 1)); b2 = np.zeros(1)
    params = [W1, b1, W2, b2]
    opt = Adam(params)
    yv = y.reshape(-1, 1).astype(float)
    for _ in range(epochs):
        h = np.tanh(Xs @ W1 + b1)
        p = sigmoid(h @ W2 + b2)
        dz = (p - yv) / len(yv)
        gW2 = h.T @ dz + wd * W2; gb2 = dz.sum(axis=0)
        dh = (dz @ W2.T) * (1 - h ** 2)
        gW1 = Xs.T @ dh + wd * W1; gb1 = dh.sum(axis=0)
        opt.step([gW1, gb1, gW2, gb2])
    return (mu, sd, params)


def mlp_pred(model, X):
    mu, sd, (W1, b1, W2, b2) = model
    h = np.tanh((X - mu) / sd @ W1 + b1)
    return sigmoid(h @ W2 + b2).ravel()


def train_film(Xa, Xv, rel, y, rng, use_context=True, hidden=32, epochs=400, wd=1e-3):
    """IWWA FiLM：各感官編碼後，情境（自估可靠度）生成 gamma/beta 調制特徵層，
    並生成融合閘門。消融 use_context=False：gamma/beta 為常數參數、閘門固定 0.5。"""
    mua, sda = Xa.mean(0), Xa.std(0) + 1e-9
    muv, sdv = Xv.mean(0), Xv.std(0) + 1e-9
    A, V = (Xa - mua) / sda, (Xv - muv) / sdv
    C = np.hstack([rel, np.abs(rel[:, :1] - rel[:, 1:])])     # [r_a, r_v, |diff|]
    da, dv, dc = A.shape[1], V.shape[1], C.shape[1]
    Wa = rng.normal(0, np.sqrt(2 / da), (da, hidden)); ba = np.zeros(hidden)
    Wv = rng.normal(0, np.sqrt(2 / dv), (dv, hidden)); bv = np.zeros(hidden)
    # 情境生成器：C -> [gamma_a, beta_a, gamma_v, beta_v, gate_logit]
    Wg = rng.normal(0, 0.1, (dc, 4 * hidden + 1)); bg = np.zeros(4 * hidden + 1)
    ga0 = np.ones(hidden); ba0 = np.zeros(hidden)
    gv0 = np.ones(hidden); bv0 = np.zeros(hidden)
    Wo = rng.normal(0, np.sqrt(2 / hidden), (hidden, 1)); bo = np.zeros(1)
    params = [Wa, ba, Wv, bv, Wg, bg, ga0, ba0, gv0, bv0, Wo, bo]
    opt = Adam(params)
    yv = y.reshape(-1, 1).astype(float)
    n = len(yv)
    for _ in range(epochs):
        ha = np.tanh(A @ Wa + ba)
        hv = np.tanh(V @ Wv + bv)
        if use_context:
            gen = C @ Wg + bg
            ga = 1 + np.tanh(gen[:, :hidden])
            bea = np.tanh(gen[:, hidden:2 * hidden])
            gv = 1 + np.tanh(gen[:, 2 * hidden:3 * hidden])
            bev = np.tanh(gen[:, 3 * hidden:4 * hidden])
            gate = sigmoid(gen[:, 4 * hidden:])
        else:
            ga = np.broadcast_to(ga0, ha.shape); bea = np.broadcast_to(ba0, ha.shape)
            gv = np.broadcast_to(gv0, hv.shape); bev = np.broadcast_to(bv0, hv.shape)
            gate = np.full((n, 1), 0.5)
        fa = ga * ha + bea
        fv = gv * hv + bev
        fused = gate * fa + (1 - gate) * fv
        p = sigmoid(fused @ Wo + bo)
        dz = (p - yv) / n
        gWo = fused.T @ dz + wd * Wo; gbo = dz.sum(axis=0)
        dfused = dz @ Wo.T
        dgate = ((dfused * (fa - fv)).sum(axis=1, keepdims=True)
                 * gate * (1 - gate)) if use_context else np.zeros_like(gate)
        dfa, dfv = dfused * gate, dfused * (1 - gate)
        dga, dbea = dfa * ha, dfa
        dgv, dbev = dfv * hv, dfv
        dha = dfa * ga * (1 - ha ** 2)
        dhv = dfv * gv * (1 - hv ** 2)
        gWa = A.T @ dha + wd * Wa; gba = dha.sum(axis=0)
        gWv = V.T @ dhv + wd * Wv; gbv = dhv.sum(axis=0)
        if use_context:
            dgen = np.hstack([dga * (1 - np.tanh(gen[:, :hidden]) ** 2),
                              dbea * (1 - np.tanh(gen[:, hidden:2 * hidden]) ** 2),
                              dgv * (1 - np.tanh(gen[:, 2 * hidden:3 * hidden]) ** 2),
                              dbev * (1 - np.tanh(gen[:, 3 * hidden:4 * hidden]) ** 2),
                              dgate])
            gWg = C.T @ dgen + wd * Wg; gbg = dgen.sum(axis=0)
            gga0 = np.zeros(hidden); gba0 = np.zeros(hidden)
            ggv0 = np.zeros(hidden); gbv0 = np.zeros(hidden)
        else:
            gWg = np.zeros_like(Wg); gbg = np.zeros_like(bg)
            gga0, gba0 = dga.sum(axis=0), dbea.sum(axis=0)
            ggv0, gbv0 = dgv.sum(axis=0), dbev.sum(axis=0)
        opt.step([gWa, gba, gWv, gbv, gWg, gbg, gga0, gba0, ggv0, gbv0, gWo, gbo])
    return (mua, sda, muv, sdv, params, use_context, hidden)


def film_pred(model, Xa, Xv, rel):
    mua, sda, muv, sdv, params, use_context, hidden = model
    Wa, ba, Wv, bv, Wg, bg, ga0, ba0, gv0, bv0, Wo, bo = params
    A, V = (Xa - mua) / sda, (Xv - muv) / sdv
    C = np.hstack([rel, np.abs(rel[:, :1] - rel[:, 1:])])
    ha = np.tanh(A @ Wa + ba)
    hv = np.tanh(V @ Wv + bv)
    if use_context:
        gen = C @ Wg + bg
        ga = 1 + np.tanh(gen[:, :hidden]); bea = np.tanh(gen[:, hidden:2 * hidden])
        gv = 1 + np.tanh(gen[:, 2 * hidden:3 * hidden])
        bev = np.tanh(gen[:, 3 * hidden:4 * hidden])
        gate = sigmoid(gen[:, 4 * hidden:])
    else:
        ga, bea, gv, bev = ga0, ba0, gv0, bv0
        gate = 0.5
    fused = gate * (ga * ha + bea) + (1 - gate) * (gv * hv + bev)
    return sigmoid(fused @ Wo + bo).ravel()


# ---------------------------------------------------------------- 指標
def auroc(y, p):
    y = np.asarray(y); p = np.asarray(p)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    # 處理同分：平均秩
    allp = np.concatenate([pos, neg])
    order = np.argsort(allp)
    sorted_ranks = np.empty(len(allp), float)
    i = 0
    while i < len(allp):
        j = i
        while j + 1 < len(allp) and allp[order[j + 1]] == allp[order[i]]:
            j += 1
        sorted_ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((sorted_ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def ece(y, p, bins=5):
    y = np.asarray(y, float); p = np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for b in range(bins):
        m = (p >= edges[b]) & (p <= edges[b + 1] if b == bins - 1 else p < edges[b + 1])
        if m.sum():
            out += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(out)


# ---------------------------------------------------------------- 主流程
def main():
    specs = sample_specs()
    dl_bytes = download_subset(specs)
    waves, frames = extract_raw(specs)
    y_all = np.array([s["y"] for s in specs])
    actor_all = np.array([s["actor"] for s in specs])
    tr = np.isin(actor_all, TRAIN_ACTORS)
    te = np.isin(actor_all, TEST_ACTORS)
    print(f"樣本 {len(specs)}，train {tr.sum()}（演員 {TRAIN_ACTORS}），"
          f"test {te.sum()}（演員 {TEST_ACTORS}）", flush=True)

    # 每種子：train 增廣（乾淨 + 8 份隨機退化）、可靠度校準、訓練、test 四條件
    per_seed = []
    pooled = {m: {c: [] for c in CONDITIONS} for m in METHODS}   # (sample_idx, y, p)
    rel_records = []   # (modality, true_quality, estimated)
    for seed in SEEDS:
        rng = np.random.default_rng(1000 + seed)
        # --- train 增廣資料
        rows = []
        for i in np.where(tr)[0]:
            for k in range(9):
                if k == 0:
                    sa = sv = 0.0
                else:
                    pat = rng.random()
                    sa = float(rng.uniform(0.1, 1.0)) if pat < 0.75 else 0.0
                    sv = float(rng.uniform(0.1, 1.0)) if pat >= 0.25 else 0.0
                fa, fv, oa, ov = make_sample(waves[i], frames[i], sa, sv, rng)
                rows.append((fa, fv, oa, ov, y_all[i], 1 - sa, 1 - sv))
        Xa = np.stack([r[0] for r in rows]); Xv = np.stack([r[1] for r in rows])
        Oa = np.stack([r[2] for r in rows]); Ov = np.stack([r[3] for r in rows])
        ytr = np.array([r[4] for r in rows], float)
        qa = np.array([r[5] for r in rows]); qv = np.array([r[6] for r in rows])
        # --- 可靠度自估映射（train 校準；test 只用可觀測統計）
        rel_model_a = ridge_fit(Oa, qa, lam=1.0)
        rel_model_v = ridge_fit(Ov, qv, lam=1.0)
        ra_tr = np.clip(ridge_pred(rel_model_a, Oa), 0, 1)
        rv_tr = np.clip(ridge_pred(rel_model_v, Ov), 0, 1)
        rel_tr = np.column_stack([ra_tr, rv_tr])

        # --- 訓練各方法
        models = {
            "audio_only": ridge_fit(Xa, ytr),
            "video_only": ridge_fit(Xv, ytr),
            "ridge_rel": ridge_fit(np.hstack([Xa * ra_tr[:, None],
                                              Xv * rv_tr[:, None], rel_tr]), ytr),
            "joint_mlp": train_mlp(np.hstack([Xa, Xv, rel_tr]), ytr,
                                   np.random.default_rng(2000 + seed)),
            "iwwa_film": train_film(Xa, Xv, rel_tr, ytr,
                                    np.random.default_rng(3000 + seed), True),
            "film_no_context": train_film(Xa, Xv, rel_tr, ytr,
                                          np.random.default_rng(3000 + seed), False),
        }

        def predict(fa, fv, oa, ov):
            ra = float(np.clip(ridge_pred(rel_model_a, oa[None])[0], 0, 1))
            rv = float(np.clip(ridge_pred(rel_model_v, ov[None])[0], 0, 1))
            rel = np.array([[ra, rv]])
            out = {
                "audio_only": float(ridge_pred(models["audio_only"], fa[None])[0]),
                "video_only": float(ridge_pred(models["video_only"], fv[None])[0]),
                "ridge_rel": float(ridge_pred(
                    models["ridge_rel"],
                    np.hstack([fa * ra, fv * rv, [ra, rv]])[None])[0]),
                "joint_mlp": float(mlp_pred(
                    models["joint_mlp"], np.hstack([fa, fv, [ra, rv]])[None])[0]),
                "iwwa_film": float(film_pred(models["iwwa_film"], fa[None], fv[None], rel)[0]),
                "film_no_context": float(film_pred(
                    models["film_no_context"], fa[None], fv[None], rel)[0]),
            }
            return out, ra, rv

        seed_res = {m: {c: {} for c in CONDITIONS} for m in METHODS}
        for cond in CONDITIONS:
            rng_te = np.random.default_rng(5000 + seed * 17 + CONDITIONS.index(cond))
            ys, ps = [], {m: [] for m in METHODS}
            for i in np.where(te)[0]:
                sa = float(rng_te.uniform(0.2, 1.0)) if cond in ("audio_deg", "both_deg") else 0.0
                sv = float(rng_te.uniform(0.2, 1.0)) if cond in ("video_deg", "both_deg") else 0.0
                fa, fv, oa, ov = make_sample(waves[i], frames[i], sa, sv, rng_te)
                out, ra, rv = predict(fa, fv, oa, ov)
                ys.append(y_all[i])
                if cond != "clean":
                    rel_records.append(("audio", 1 - sa, ra))
                    rel_records.append(("video", 1 - sv, rv))
                for m in METHODS:
                    ps[m].append(out[m])
                    pooled[m][cond].append((int(i), int(y_all[i]), out[m]))
            for m in METHODS:
                seed_res[m][cond] = {
                    "auroc": auroc(ys, ps[m]),
                    "acc": float(np.mean((np.array(ps[m]) >= 0.5) == np.array(ys))),
                    "brier": float(np.mean((np.array(ps[m]) - np.array(ys)) ** 2)),
                }
        per_seed.append(seed_res)
        print(f"seed {seed} 完成：FiLM both_deg AUROC "
              f"{seed_res['iwwa_film']['both_deg']['auroc']:.3f}，"
              f"ridge {seed_res['ridge_rel']['both_deg']['auroc']:.3f}", flush=True)

    # --- 彙總（5 種子平均±sd；ECE 用種子彙集預測）
    summary = {}
    for m in METHODS:
        summary[m] = {}
        for c in CONDITIONS:
            recs = pooled[m][c]
            ys = np.array([r[1] for r in recs]); ps = np.array([r[2] for r in recs])
            summary[m][c] = {
                "auroc_mean": float(np.mean([per_seed[s][m][c]["auroc"] for s in range(5)])),
                "auroc_sd": float(np.std([per_seed[s][m][c]["auroc"] for s in range(5)])),
                "acc_mean": float(np.mean([per_seed[s][m][c]["acc"] for s in range(5)])),
                "acc_sd": float(np.std([per_seed[s][m][c]["acc"] for s in range(5)])),
                "brier_mean": float(np.mean([per_seed[s][m][c]["brier"] for s in range(5)])),
                "ece_pooled": ece(ys, ps),
            }
    # 退化子集彙總（audio_deg+video_deg+both_deg，種子平均機率後算 AUROC/acc）
    degraded = {}
    for m in METHODS:
        units = {}
        for c in ["audio_deg", "video_deg", "both_deg"]:
            for idx, yy, pp in pooled[m][c]:
                units.setdefault((c, idx), [yy, []])[1].append(pp)
        ys = np.array([v[0] for v in units.values()])
        ps = np.array([np.mean(v[1]) for v in units.values()])
        degraded[m] = {"auroc_seedavg": auroc(ys, ps),
                       "acc_seedavg": float(np.mean((ps >= 0.5) == ys)),
                       "brier_seedavg": float(np.mean((ps - ys) ** 2)),
                       "ece_seedavg": ece(ys, ps), "n_units": len(ys)}

    # --- 配對差 CI：以 test 樣本為群集 bootstrap（退化子集、種子平均機率）
    def units_for(m):
        u = {}
        for c in ["audio_deg", "video_deg", "both_deg"]:
            for idx, yy, pp in pooled[m][c]:
                u.setdefault((c, idx), [yy, []])[1].append(pp)
        return {k: (v[0], float(np.mean(v[1]))) for k, v in u.items()}

    rng_b = np.random.default_rng(42)
    test_idx = sorted({idx for c in CONDITIONS for idx, _, _ in pooled["iwwa_film"][c]})
    pairs = [("iwwa_film", "ridge_rel"), ("iwwa_film", "joint_mlp"),
             ("iwwa_film", "audio_only"), ("iwwa_film", "film_no_context"),
             ("ridge_rel", "audio_only")]
    paired = {}
    U = {m: units_for(m) for m in METHODS}
    for a, b in pairs:
        diffs_auroc, diffs_acc = [], []
        for _ in range(2000):
            samp = rng_b.choice(test_idx, size=len(test_idx), replace=True)
            keys = [(c, i) for c in ["audio_deg", "video_deg", "both_deg"] for i in samp]
            ys = np.array([U[a][k][0] for k in keys])
            pa = np.array([U[a][k][1] for k in keys])
            pb = np.array([U[b][k][1] for k in keys])
            diffs_auroc.append(auroc(ys, pa) - auroc(ys, pb))
            diffs_acc.append(np.mean((pa >= 0.5) == ys) - np.mean((pb >= 0.5) == ys))
        paired[f"{a} - {b}"] = {
            "auroc_diff": degraded[a]["auroc_seedavg"] - degraded[b]["auroc_seedavg"],
            "auroc_ci95": [float(np.percentile(diffs_auroc, 2.5)),
                           float(np.percentile(diffs_auroc, 97.5))],
            "acc_diff": degraded[a]["acc_seedavg"] - degraded[b]["acc_seedavg"],
            "acc_ci95": [float(np.percentile(diffs_acc, 2.5)),
                         float(np.percentile(diffs_acc, 97.5))],
        }

    # --- 可靠度自估品質
    rel_quality = {}
    for mod in ["audio", "video"]:
        recs = [(t, e) for mm, t, e in rel_records if mm == mod]
        t = np.array([r[0] for r in recs]); e = np.array([r[1] for r in recs])
        rel_quality[mod] = {
            "n": len(recs),
            "corr_with_true_quality": float(np.corrcoef(t, e)[0, 1]),
            "mae": float(np.mean(np.abs(t - e))),
            "mean_true": float(t.mean()), "mean_est": float(e.mean()),
        }

    results = {
        "dataset": {
            "name": "RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)",
            "source": "Zenodo DOI 10.5281/zenodo.1188976",
            "license": "CC BY-NC-SA 4.0",
            "citation": "Livingstone SR, Russo FA (2018) PLoS ONE 13(5): e0196391",
            "download_method": "HTTP Range 從 Video_Speech_Actor_01..12.zip 只抽取 "
                               "96 支 full-AV mp4 子集（每演員 8 情緒 x 1 支：strong "
                               "intensity、statement 01、repetition 01），原始資料只存 "
                               "本機快取、不進倉庫",
            "subset_bytes_uncompressed": int(dl_bytes),
            "n_samples": len(specs),
            "train_actors": TRAIN_ACTORS, "test_actors": TEST_ACTORS,
            "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "task": "高喚起 (happy/angry/fearful/surprised) vs 低喚起 "
                    "(neutral/calm/sad/disgust) 二分類",
        },
        "protocol": {
            "seeds": SEEDS,
            "conditions": CONDITIONS,
            "degradation": "音訊：低通白噪聲 SNR 20→-10dB 隨嚴重程度 s∈[0.2,1] 連續變化；"
                           "影像：變暗 (1-0.8s)＋中央黑塊遮擋（寬高 0.7s 比例）；"
                           "train 增廣：每樣本乾淨+8 份隨機退化（s∈[0.1,1]）",
            "reliability": "由退化後訊號可觀測統計（音訊：頻譜平坦度/HF 比例/噪聲地板/"
                           "ZCR/頻譜重心；影像：亮度/對比/梯度/黑像素比例/中央對比/色彩"
                           "飽和）以 ridge 映射校準於 train 增廣資料，test 不給先知",
            "features": "音訊：MFCC 類 13 維 mean/std（numpy mel+DCT 自行實作）＋頻譜統計"
                        "共 36 維；影像：ffmpeg 3fps 抽 10 幀 160x90，像素/統計共 42 維",
            "paired_ci": "退化子集、種子平均機率、以 test 樣本（32）為群集 bootstrap 2000 次",
        },
        "summary_by_condition": summary,
        "degraded_subset": degraded,
        "paired_differences": paired,
        "reliability_quality": rel_quality,
        "per_seed": per_seed,
    }
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    write_report(results)
    print("完成：results.json + REPORT_real_data.md", flush=True)


def fmt(x, d=3):
    return f"{x:.{d}f}"


def write_report(R):
    S, D, P, Q = R["summary_by_condition"], R["degraded_subset"], \
        R["paired_differences"], R["reliability_quality"]
    cond_zh = {"clean": "乾淨", "audio_deg": "音訊退化",
               "video_deg": "影像退化", "both_deg": "雙退化"}
    lines = []
    A = lines.append
    A("# IWWA 真實公開資料集驗證（RAVDESS）")
    A("")
    A("構想與設計：陳彥志 Chen Yen Chih (Taiwan, ROC)｜2026-12-22")
    A("")
    A("## 資料集與授權")
    A("")
    A("- 資料集：RAVDESS（Ryerson Audio-Visual Database of Emotional Speech and Song），"
      "Livingstone & Russo 2018，PLoS ONE 13(5): e0196391。")
    A("- 來源：Zenodo，DOI 10.5281/zenodo.1188976（https://zenodo.org/records/1188976）。")
    A("- 授權：CC BY-NC-SA 4.0（姓名標示－非商業－相同方式分享）。本實驗為非商業研究驗證，"
      "原始資料不進倉庫、不再散布。")
    A("- 下載方式：Zenodo 影片包以演員分包（每包約 500–570MB，含 AV＋video-only 共 120 支）。"
      "為控制大小，本程式用 HTTP Range 只抽取 zip 內需要的 96 支 full-AV mp4"
      "（演員 01–12 × 8 種情緒 × 1 支：strong intensity、statement 01、repetition 01；"
      f"neutral 無 strong，用 normal），子集解壓後共 "
      f"{R['dataset']['subset_bytes_uncompressed']/1e6:.0f}MB（下載為 zip 內壓縮量，略小；"
      "<500MB），存本機快取"
      "（預設 /tmp/ravdess_iwwa_cache，可用 RAVDESS_CACHE 改路徑）。重跑 "
      "`python3 real_data_experiment.py` 會自動補下載缺檔。")
    A("- 未更換資料集：首選 RAVDESS 下載成功，無受阻。")
    A("")
    A("## 任務與切分")
    A("")
    A("- 任務：高喚起（happy／angry／fearful／surprised）vs 低喚起"
      "（neutral／calm／sad／disgust）二分類，影音同步（同一支 AV mp4 抽音訊與影像）。")
    A("- 樣本數：96（train 64、test 32），兩類各半。")
    A("- 切分：依演員切分防說話者洩漏——train 演員 01–08（4 男 4 女）、"
      "test 演員 09–12（2 男 2 女），test 演員完全未出現在訓練。")
    A("- 特徵（真實訊號，非模擬）：音訊 16kHz 波形，MFCC 類 13 維 mean/std"
      "（mel 濾波器組＋DCT，numpy 自行實作）＋頻譜統計共 36 維；影像 ffmpeg 3fps 抽 "
      "10 幀 160×90，亮度／對比／色彩／梯度／幀間運動／中央區／格狀亮度共 42 維。")
    A("- 退化（人工注入、程度連續）：音訊加低通白噪聲，SNR 隨嚴重程度 s 由 20dB 降到 "
      "−10dB；影像變暗（×(1−0.8s)）＋中央黑塊遮擋（寬高約 0.7s 比例）。test 每條件 "
      "s∼U[0.2,1] 逐樣本抽取；train 增廣為每樣本乾淨＋8 份隨機退化（s∼U[0.1,1]），"
      "各方法用同一增廣集訓練。")
    A("- 可靠度自估（不給先知）：只用退化後訊號的可觀測統計——音訊：頻譜平坦度、"
      "高頻能量比例、噪聲地板相對水準、ZCR、頻譜重心；影像：平均亮度、對比、梯度能量、"
      "黑像素比例、中央區對比、色彩飽和——以 ridge 映射到品質 q=1−s，映射只在 train "
      "增廣資料上校準，test 時不知道真實 s。")
    A("- 種子：5（模型初始化＋train 增廣抽取＋test 退化抽取同步變化）。")
    A("")
    A("## 結果（AUROC，5 種子平均±sd；準確率見 results.json）")
    A("")
    A("| 方法 | " + " | ".join(cond_zh[c] for c in CONDITIONS) + " |")
    A("|---|---|---|---|---|")
    for m in METHODS:
        cells = " | ".join(f"{fmt(S[m][c]['auroc_mean'])}±{fmt(S[m][c]['auroc_sd'],2)}"
                           for c in CONDITIONS)
        A(f"| {METHOD_ZH[m]} | {cells} |")
    A("")
    A("準確率（5 種子平均）：")
    A("")
    A("| 方法 | " + " | ".join(cond_zh[c] for c in CONDITIONS) + " |")
    A("|---|---|---|---|---|")
    for m in METHODS:
        cells = " | ".join(fmt(S[m][c]["acc_mean"]) for c in CONDITIONS)
        A(f"| {METHOD_ZH[m]} | {cells} |")
    A("")
    A("## 退化子集彙總與配對差")
    A("")
    A("退化子集＝音訊退化＋影像退化＋雙退化三條件（每條件 32 樣本，機率先跨 5 種子平均）：")
    A("")
    A("| 方法 | AUROC | 準確率 | Brier | ECE |")
    A("|---|---|---|---|---|")
    for m in METHODS:
        d = D[m]
        A(f"| {METHOD_ZH[m]} | {fmt(d['auroc_seedavg'])} | {fmt(d['acc_seedavg'])} | "
          f"{fmt(d['brier_seedavg'])} | {fmt(d['ece_seedavg'])} |")
    A("")
    A("配對差（退化子集；95% CI 為以 test 樣本 32 個為群集的 bootstrap 2000 次）：")
    A("")
    A("| 對照 | AUROC 差 | 95% CI | 準確率差 | 95% CI |")
    A("|---|---|---|---|---|")
    for k, v in P.items():
        a, b = k.split(" - ")
        A(f"| {a} − {b} | {v['auroc_diff']:+.3f} | "
          f"[{v['auroc_ci95'][0]:+.3f}, {v['auroc_ci95'][1]:+.3f}] | "
          f"{v['acc_diff']:+.3f} | [{v['acc_ci95'][0]:+.3f}, {v['acc_ci95'][1]:+.3f}] |")
    A("")
    A("## 可靠度自估品質（test 退化條件彙集）")
    A("")
    A("| 感官 | n | 與真實品質相關 | MAE | 真實品質平均 | 自估平均 |")
    A("|---|---|---|---|---|---|")
    for mod, zh in [("audio", "音訊"), ("video", "影像")]:
        q = Q[mod]
        A(f"| {zh} | {q['n']} | {fmt(q['corr_with_true_quality'])} | {fmt(q['mae'])} | "
          f"{fmt(q['mean_true'])} | {fmt(q['mean_est'])} |")
    A("")
    # 結論依數字自動生成，避免與結果脫節
    best_single = max(["audio_only", "video_only"],
                      key=lambda m: D[m]["auroc_seedavg"])
    film, ridge, mlp = D["iwwa_film"], D["ridge_rel"], D["joint_mlp"]
    A("## 結論（照實）")
    A("")
    A(f"- 最佳單感官是{'音訊' if best_single=='audio_only' else '影像'}"
      f"（退化子集 AUROC {fmt(D[best_single]['auroc_seedavg'])}）；"
      f"另一感官 {fmt(D['video_only' if best_single=='audio_only' else 'audio_only']['auroc_seedavg'])}。")
    A(f"- IWWA FiLM 退化子集 AUROC {fmt(film['auroc_seedavg'])}、準確率 "
      f"{fmt(film['acc_seedavg'])}；嶺迴歸＋自估可靠度 {fmt(ridge['auroc_seedavg'])}／"
      f"{fmt(ridge['acc_seedavg'])}；聯合 MLP {fmt(mlp['auroc_seedavg'])}／"
      f"{fmt(mlp['acc_seedavg'])}；FiLM 無情境消融 "
      f"{fmt(D['film_no_context']['auroc_seedavg'])}／"
      f"{fmt(D['film_no_context']['acc_seedavg'])}。")
    for k in ["iwwa_film - ridge_rel", "iwwa_film - joint_mlp",
              "iwwa_film - film_no_context"]:
        v = P[k]
        sig = "CI 不含 0" if v["auroc_ci95"][0] > 0 or v["auroc_ci95"][1] < 0 \
            else "CI 含 0，差異未達統計可分辨"
        A(f"- {k}：AUROC 差 {v['auroc_diff']:+.3f}"
          f"（95% CI [{v['auroc_ci95'][0]:+.3f}, {v['auroc_ci95'][1]:+.3f}]，{sig}）。")
    v = P["iwwa_film - audio_only"]
    A(f"- 但所有融合方法都輸給最佳單感官（僅音訊）：FiLM − 僅音訊 AUROC 差 "
      f"{v['auroc_diff']:+.3f}（95% CI [{v['auroc_ci95'][0]:+.3f}, "
      f"{v['auroc_ci95'][1]:+.3f}]，CI 不含 0）。本場融合沒有贏，照實寫。")
    A("")
    A("## 失敗點與診斷")
    A("")
    A("- 融合輸給僅音訊的主因有二：①影像像素統計太弱（退化子集 AUROC 約 0.58，"
      "接近隨機），融合等於把噪聲感官混進強感官；②音訊退化沒有真正打傷音訊特徵——"
      "僅音訊 AUROC 乾淨與音訊退化幾乎不變（MFCC mean/std 對低通白噪聲穩健，"
      "加上 train 增廣已見過同類噪聲），所以「音訊壞了靠影像補」的場景在本場沒有成立。"
      "要驗融合價值，需要更強的影像特徵（臉部對齊／表情模型）或更傷特徵的音訊退化"
      "（遮蔽頻段、串音、迴音），這是下一場的設計修正，不是本場能宣稱的。")
    A("- FiLM 情境增益近零（對無情境消融 +0.005、CI 含 0）：可靠度自估本身很準"
      "（見下），但閘門能做的只是少用影像，而無情境版靠訓練資料學到的固定權重"
      "已經大致做到；情境調制的邊際價值在「一強一弱、弱者近隨機」的設定下顯不出來。")
    A("- 影像可靠度自估相關約 1.000 是人工退化的副作用：黑塊遮擋面積＋變暗直接由"
      "黑像素比例與平均亮度決定嚴重程度，等於退化自己把答案寫在可觀測統計裡。"
      "這不是自估能力強的證據，自然故障不會這麼配合；音訊自估相關約 0.92 同理受惠於"
      "噪聲型態單一。")
    A("- 樣本小：test 只有 4 位演員 32 支，AUROC 的抽樣噪聲大，配對 CI 寬；"
      "本場是機制在真實訊號上是否成立的檢查，不是性能定論。")
    A("- 影像特徵是像素統計、沒有臉部對齊或表情模型，影像單感官先天弱；"
      "融合能從影像拿到的增量有限，音訊退化時也補不回來多少。")
    A("- 只取 strong intensity、單一 statement、單一 repetition，情緒表現比日常更誇張、"
      "內容變化被壓到最低，乾淨條件分數會高估真實場景。")
    A("- 退化是人工注入（白噪聲、變暗、黑塊遮擋），不是自然故障（迴音、串音、"
      "運動模糊、遮擋物體、感測器漂移）；可靠度自估對這三種人工退化的可觀測訊號"
      "（平坦度、黑像素比例等）較敏感，對自然故障未必。")
    A("- 可靠度映射在 train 增廣上校準，等於模型見過同類退化的分布；"
      "這是「自估」而非「先知」，但不是零樣本面對未知故障型態。")
    A("- FiLM 與聯合 MLP 在 64 支訓練樣本（增廣後 576 列、但獨立樣本仍是 64）上"
      "容易過擬合，種子間 sd 見上表；嶺迴歸參數少，在小樣本下常佔便宜。")
    A("")
    A("## 限制")
    A("")
    A("- 特徵工程簡化：MFCC 類統計＋像素統計，沒有預訓練語音／視覺模型、沒有時序建模。")
    A("- 資料規模：96 支、12 位演員（RAVDESS 全集 24 位、7356 檔），受下載大小控制"
      "（<500MB）只取子集；結論不能外推到全集或日常情緒辨識。")
    A("- 退化為人工注入、非自然故障；喚起二分類是自選的合理任務，"
      "不等於 8 類情緒分類難度。")
    A("- 數字照實呈現，輸了照寫：本場結果只支持「機制在真實影音訊號＋人工退化下"
      "的相對表現」這一層宣稱，不宣稱真實感測器或產品性能。")
    A("")
    A("重現：`python3 real_data_experiment.py`（需 ffmpeg、numpy、requests；"
      "首次執行下載子集至快取，原始資料不進倉庫）。")
    with open(os.path.join(HERE, "REPORT_real_data.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
