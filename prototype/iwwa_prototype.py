# 本能經緯架構 IWWA 最小原型（L0-L3）
# 構想與設計：陳彥志｜原型實作：小M（協助）｜2026-12-22
# 示範：接杯子（反射快路徑 vs 語言規劃 vs 端到端對照）、外圍預警（影子先行）、
# 跨感官互推（看布推質感）、來源標示、感官補償權重、環境先兆整合。
# 誠實邊界：這是機制示範模擬，不是訓練好的模型。
# 【重要】各條件的反應延遲與估計噪聲是「假設的常數」（見 catch_trial），不是學出來的。
# 成功率差距由這些常數決定，因此不構成對架構的證明；請看 sensitivity() 的敏感度分析。
import random, math
from dataclasses import dataclass, field

# ---------- L0 身體圖式與先天先驗 ----------
@dataclass
class BodySchema:
    hand_x: float = 0.0
    hand_speed: float = 2.2      # 手部最大速度 m/s（身體能力上限）
    reach: float = 0.9
    gravity: float = 9.81        # 先天先驗：重力（凍結）
    priors_frozen: bool = True

# ---------- 物件槽記錄（層間介面） ----------
@dataclass
class Slot:
    slot_id: str
    t: float
    z_shared: dict = field(default_factory=dict)
    residuals: dict = field(default_factory=dict)
    confidence: float = 0.0
    source: str = "inference"    # direct / observed / inference / imagination
    provenance: list = field(default_factory=list)

def derive(slot, new_source, note):
    # 來源標示規則：推論不得升級為親身（H4）
    order = {"direct":0,"observed":1,"inference":2,"imagination":3}
    s = new_source if order[new_source] >= order[slot.source] else slot.source
    return Slot(slot.slot_id, slot.t, dict(slot.z_shared), dict(slot.residuals),
                slot.confidence*0.95, s, slot.provenance+[note])

# ---------- 接杯子模擬 ----------
def catch_trial(rng, mode, sigma=None):
    """杯子自高度 h、水平位置 x 落下；手須在落地前移到 x 附近。"""
    body = BodySchema()
    h = rng.uniform(0.6, 1.4); x = rng.uniform(-0.7, 0.7)
    t_fall = math.sqrt(2*h/body.gravity)
    if mode == "full":            # IWWA：外圍預警(影子先行)+反射快路徑+重力先驗
        t_react = 0.06            # 影子/餘光先行觸發
        x_est = x + rng.gauss(0, 0.03)
    elif mode == "language":      # 只有語言規劃：慢
        t_react = 0.32
        x_est = x + rng.gauss(0, 0.05)
    elif mode == "end2end":       # 強對照：同延遲端到端學習策略，無先驗、估計較吵
        t_react = 0.06
        x_est = x + rng.gauss(0, 0.16)
    elif mode == "no_prior":      # 無先天先驗：不知重力，落點/時機估計差
        t_react = 0.10
        x_est = x + rng.gauss(0, 0.12)
    if sigma is not None:          # 敏感度分析：覆寫估計噪聲
        x_est = x + rng.gauss(0, sigma)
    t_move = abs(x_est - body.hand_x)/body.hand_speed
    caught = (t_react + t_move <= t_fall) and abs(x_est-x) <= 0.09
    return caught

def run_catch(n=2000, seeds=5):
    out={}
    for mode in ["full","language","end2end","no_prior"]:
        rates=[]
        for s in range(seeds):
            rng=random.Random(1000+s)
            rates.append(sum(catch_trial(rng,mode) for _ in range(n))/n)
        out[mode]=(sum(rates)/len(rates), min(rates), max(rates))
    return out

def sensitivity(n=2000, seeds=5):
    """把「端到端對照」的估計噪聲從 0.03 掃到 0.16（延遲固定 0.06 秒，與完整架構相同）。
    結論：噪聲相同時兩者無差別；所謂優勢完全來自「假設先驗讓估計更準」這個設定。
    這個設定是否成立，必須用真實／學習實驗檢驗（H2），不能由本模擬證明。"""
    rows = []
    for sg in [0.03, 0.05, 0.07, 0.09, 0.12, 0.16]:
        rates = []
        for s in range(seeds):
            rng = random.Random(2000+s)
            rates.append(sum(catch_trial(rng, "end2end", sigma=sg) for _ in range(n))/n)
        rows.append((sg, sum(rates)/len(rates)))
    return rows

# ---------- 跨感官互推：看布推質感＋痕跡敘事 ----------
def cloth_inference(wrinkle, sheen, fray):
    """視覺特徵 -> 觸覺質感與使用歷史推論（來源標示 inference）。"""
    softness = max(0.0,min(1.0, 0.7*sheen + 0.3*(1-wrinkle)))
    wear = max(0.0,min(1.0, 0.6*fray + 0.4*wrinkle))
    story = "長期使用、常洗滌" if wear>0.6 else ("偶爾使用" if wear>0.3 else "接近全新")
    slot = Slot("cloth",0.0,{"softness":round(softness,2),"wear":round(wear,2),"story":story},
                {"vision":[wrinkle,sheen,fray]},0.75,"inference",["vision->touch/history"])
    return slot

# ---------- 感官補償：權重重分配 ----------
def reweight(weights, lost):
    w=dict(weights); w[lost]=0.0; tot=sum(w.values()) or 1
    return {k:round(v/tot,3) for k,v in w.items()}

# ---------- 環境先兆整合：弱訊號 -> 下雨機率 ----------
def rain_probability(pressure_drop, humidity, petrichor, knee_pain, cloud_dark):
    z = -2.2 + 1.6*pressure_drop + 1.4*humidity + 1.1*petrichor + 0.5*knee_pain + 1.2*cloud_dark
    return round(1/(1+math.exp(-z)),3)

if __name__ == "__main__":
    print("== 接杯子（機制示意；延遲與噪聲為假設常數，非學習結果）==")
    for k,(m,lo,hi) in run_catch().items():
        print(f"{k:10s} 成功率 {m:.1%}（種子範圍 {lo:.1%}-{hi:.1%}）")
    print("\n== 敏感度：端到端對照的估計噪聲 sigma（延遲同為 0.06 秒）==")
    for sg, r in sensitivity():
        print(f"sigma={sg:.2f}  成功率 {r:.1%}")
    print("（sigma 與完整架構相同時成功率相同；差距來自假設，不是證據。）")
    print("\n== 看布推質感（痕跡敘事）==")
    print(cloth_inference(0.8,0.3,0.7))
    print("\n== 來源標示 H4：推論不得升級為親身 ==")
    s=cloth_inference(0.2,0.9,0.1); print(derive(s,"direct","attempt upgrade").source)
    print("\n== 感官補償：失去視覺後權重 ==")
    print(reweight({"vision":0.5,"hearing":0.25,"touch":0.25},"vision"))
    print("\n== 環境先兆：下雨機率 ==")
    print("訊號齊全:",rain_probability(1,1,1,1,1)," 只有膝蓋痛:",rain_probability(0,0,0,1,0))
