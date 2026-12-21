# 把你的模型接進 IWWA-SimTouch-v0：實作 fit / predict，交給 evaluate()。
# 在 benchmark/ 目錄執行：python3 examples/my_model_template.py（或把本檔複製過去）
# 授權：PolyForm Noncommercial License 1.0.0
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from iwwa_bench import evaluate, summarize

class MyModel:
    name = "my_model"
    def fit(self, data, rel, seed=0):
        # data: dict 模態 -> (n, d)，含 vision(12)、tactile(10)、audio(8)、env(6)
        # rel : dict 模態 -> (n,) 各感官可靠度（模擬中近乎先知，見 README）
        self.mean = data["tactile"].mean(0)          # 這裡換成你的訓練
    def predict(self, data, rel):
        # 測試時 data["tactile"] 已被清零，請只用 vision / audio / env
        n = len(data["vision"])
        return np.tile(self.mean, (n, 1))             # 這裡換成你的預測，形狀 (n, 10)

if __name__ == "__main__":
    s = summarize(evaluate(lambda: MyModel()))
    for k, (m, sd) in s.items():
        print(f"{k:9s} {m:.4f} ± {sd:.4f}")
