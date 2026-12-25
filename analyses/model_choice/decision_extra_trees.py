"""Decision value with extra-trees property predictions (80 descriptors, tuned settings of model/03_baselines.py). usage: decision_extra_trees.py SPLIT_SEED
Rules as in confidence/a3_decision.py. 'framework, extra-trees properties': S1 oscillator strength and S1 character from extra trees; confidence objectives, weights and front unchanged (surrogate)."""
import json, sys, numpy as np, pandas as pd
from pathlib import Path
R=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(R/'retraining'),str(R/'model')]
import summary as S_; import common as C
from sklearn.ensemble import ExtraTreesClassifier
s=int(sys.argv[1]); n='published' if s==123 else f'split_{s}'; x=S_.Run(n); f=R/f'model/baseline_preds/s{s}_ExtraTrees__80_descriptors_'; e=pd.read_csv(f'{f}.csv'); e.index=[f'd{a}_a{b}' for a,b in zip(e.A,e.B)]; e=e.loc[x.pairs]
k=json.load(open(f'{f}.json'))['config']['S1_Character'][0]; tr,va,te,_=C.split(s); D=C.Xdesc(C.df); ix={f'd{a}_a{b}':i for i,(a,b) in enumerate(zip(C.df.Mol_A_idx,C.df.Mol_B_idx))}; ho=np.array([ix[p] for p in x.pairs]); y=C.df.S1_Character.to_numpy(int)
m=ExtraTreesClassifier(300 if s==123 else 150,random_state=0,n_jobs=2,class_weight='balanced',**k).fit(D[tr],y[tr]); pr=m.predict_proba(D[ho])[:,list(m.classes_).index(2)]; cl=m.predict(D[ho]); print(s,'same classes as stored',(cl==e['p|S1_Character'].to_numpy(int)).mean())
o0=x.osc.copy(); pc=cl==2; oe=e['p|S1_Oscillator_Strength'].to_numpy(float); rows=[]
def ev(name,part,V):
    q=x.sel[part]; yo,yc=x.yo[q],x.yc[q]; g=yc&(yo<=np.quantile(yo,.25)); best=np.sort(np.where(yc,yo,np.inf)); r={}
    for K in (5,10,20,50):
        i=[np.argsort(-v,kind='stable')[:K] for v in V]; r|={f'hit@{K}':np.mean([g[j].mean() for j in i]),f'class2@{K}':np.mean([yc[j].mean() for j in i]),f'osc@{K}':np.mean([yo[j].mean() for j in i])}; r[f'regret@{K}']=r[f'osc@{K}']-best[:K].mean()
    rows.append(dict(split=s,part=part,rule=name,**r))
for part in ('val','test'):
    q=x.sel[part]; ev('framework (surrogate)',part,[x.screen(part,j)[2]['framework'] for j in range(10)]); ev('class 2, then osc (surrogate)',part,[-o0[q]+10*x.pc[q]])
    ev('osc only (extra trees)',part,[-oe[q]]); ev('class 2, then osc (extra trees)',part,[-oe[q]+10*pc[q]])
    a,b=x.osc,x.P2; x.osc,x.P2=oe,.85*pc+.15*pr; ev('framework (extra-trees properties)',part,[x.screen(part,j)[2]['framework'] for j in range(10)]); x.osc,x.P2=a,b
pd.DataFrame(rows).to_csv(f'decision_et_{s}.csv',index=False)
