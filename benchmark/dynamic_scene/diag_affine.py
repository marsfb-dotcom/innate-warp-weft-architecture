# 診斷：仿射逐維度閘門（權重可負/大於1，可做去污染扣除）與聯合 MLP 融合上限
# 構想與設計：陳彥志 Chen Yen Chih (Taiwan, ROC)｜2026-12-22
# 授權：文件 CC BY-NC 4.0、程式 PolyForm Noncommercial 1.0.0（非商業免費，商業須授權 marsfb@gmail.com）
import numpy as np, json, math
import dynamic_scene as D

class AffinePerDim(D.LearnedGatePerDim):
    def weights(self, X):
        h=np.tanh(X@self.W1+self.b1); return (h@self.W2+self.b2).reshape(-1,3,10)
    def fit(self,X,P,Y,epochs=40,lr=.01,seed=0):
        rng=np.random.default_rng(seed); n=len(X)
        params=[self.W1,self.b1,self.W2,self.b2]
        mt=[np.zeros_like(p) for p in params]; vt=[np.zeros_like(p) for p in params]; step=0
        for ep in range(epochs):
            idx=rng.permutation(n)
            for s in range(0,n,512):
                b=idx[s:s+512]; Xb,Pb,Yb=X[b],P[b],Y[b]
                h=np.tanh(Xb@self.W1+self.b1); w=(h@self.W2+self.b2).reshape(-1,3,10)
                pred=np.einsum("bid,bid->bd",w,Pb); dpred=2*(pred-Yb)/(len(b)*10)
                dw=dpred[:,None,:]*Pb; dz2=dw.reshape(len(b),30)
                dh=(dz2@self.W2.T)*(1-h**2)
                grads=[Xb.T@dh,dh.sum(0),h.T@dz2,dz2.sum(0)]; step+=1
                for i,p in enumerate(params):
                    mt[i]=.9*mt[i]+.1*grads[i]; vt[i]=.999*vt[i]+.001*grads[i]**2
                    p-=lr*(mt[i]/(1-.9**step))/(np.sqrt(vt[i]/(1-.999**step))+1e-8)
        return self

class JointMLP:
    def __init__(s,d,hidden=64,seed=0):
        rng=np.random.default_rng(seed)
        s.W1=rng.normal(0,math.sqrt(2/d),(d,hidden)); s.b1=np.zeros(hidden)
        s.W2=rng.normal(0,math.sqrt(2/hidden),(hidden,10)); s.b2=np.zeros(10)
    def pred(s,X): return np.tanh(X@s.W1+s.b1)@s.W2+s.b2
    def fit(s,X,Y,epochs=60,lr=.005,seed=0,wd=1e-4):
        rng=np.random.default_rng(seed); n=len(X)
        params=[s.W1,s.b1,s.W2,s.b2]; mt=[np.zeros_like(p) for p in params]; vt=[np.zeros_like(p) for p in params]; step=0
        for ep in range(epochs):
            idx=rng.permutation(n)
            for st in range(0,n,512):
                b=idx[st:st+512]; Xb,Yb=X[b],Y[b]
                h=np.tanh(Xb@s.W1+s.b1); pred=h@s.W2+s.b2
                dp=2*(pred-Yb)/(len(b)*10); dh=(dp@s.W2.T)*(1-h**2)
                grads=[Xb.T@dh+wd*s.W1,dh.sum(0),h.T@dp+wd*s.W2,dp.sum(0)]; step+=1
                for i,p in enumerate(params):
                    mt[i]=.9*mt[i]+.1*grads[i]; vt[i]=.999*vt[i]+.001*grads[i]**2
                    p-=lr*(mt[i]/(1-.9**step))/(np.sqrt(vt[i]/(1-.999**step))+1e-8)
        return s

def run(seed):
    rng=np.random.default_rng(seed)
    tr,te,cal=D.generate(200,rng),D.generate(100,rng),D.generate(50,rng)
    est=D.RelSelfEst().fit(tr)
    rel={k:est.estimate(v) for k,v in [("tr",tr),("te",te),("cal",cal)]}
    experts={m:D.ridge_fit(tr["data"][m],tr["data"]["tactile"],1.0) for m in D.MODS}
    P={k:np.stack([D.ridge_pred(experts[m],ds["data"][m]) for m in D.MODS],1) for k,ds in [("tr",tr),("te",te),("cal",cal)]}
    def gate_X(ds,r):
        q=D.quality_feats(ds["data"],ds["S"])
        return np.hstack([np.column_stack([r[m] for m in D.MODS])]+[q[m] for m in D.MODS]+[D.temporal_feats(r,ds["S"])])
    X={k:gate_X(ds,rel[k]) for k,ds in [("tr",tr),("te",te),("cal",cal)]}
    mu,sd=X["tr"].mean(0),X["tr"].std(0)+1e-9
    g=AffinePerDim(X["tr"].shape[1],seed=seed).fit((X["tr"]-mu)/sd,P["tr"],tr["data"]["tactile"],seed=seed)
    out={"affine_perdim":D.eval_pred(np.einsum("bid,bid->bd",g.weights((X["te"]-mu)/sd),P["te"]),
                                     np.einsum("bid,bid->bd",g.weights((X["cal"]-mu)/sd),P["cal"]),te,cal)}
    def joint_X(ds,r):
        parts=[]
        for m in D.MODS: parts+=[ds["data"][m],ds["data"][m]*r[m][:,None]]
        parts.append(np.column_stack([r[m] for m in D.MODS])); return np.hstack(parts)
    J={k:joint_X(ds,rel[k]) for k,ds in [("tr",tr),("te",te),("cal",cal)]}
    mu,sd=J["tr"].mean(0),J["tr"].std(0)+1e-9
    mlp=JointMLP(J["tr"].shape[1],seed=seed).fit((J["tr"]-mu)/sd,tr["data"]["tactile"],seed=seed)
    out["joint_mlp"]=D.eval_pred(mlp.pred((J["te"]-mu)/sd),mlp.pred((J["cal"]-mu)/sd),te,cal)
    # ridge 對照（同種子配對）
    Wr=D.ridge_fit(J["tr"],tr["data"]["tactile"],1.0)
    out["ridge_rel"]=D.eval_pred(D.ridge_pred(Wr,J["te"]),D.ridge_pred(Wr,J["cal"]),te,cal)
    return out

if __name__=="__main__":
    test=[run(s) for s in range(100,110)]
    for name in test[0]:
        print(name, {k:round(float(np.mean([r[name][k] for r in test])),4) for k in test[0][name]})
    for name in ["affine_perdim","joint_mlp"]:
        print(name,"-ridge AUROC",D.paired_ci([r[name]["auroc"]-r["ridge_rel"]["auroc"] for r in test]),
              "burst",D.paired_ci([r[name]["auroc_burst"]-r["ridge_rel"]["auroc_burst"] for r in test]),
              "ridge-name MSE",D.paired_ci([r["ridge_rel"]["mse"]-r[name]["mse"] for r in test]))
    json.dump(test,open("diag_affine_results.json","w"),indent=2)
