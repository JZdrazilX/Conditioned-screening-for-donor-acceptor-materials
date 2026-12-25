"""Surrogate against extra trees (80 descriptors) on the properties used by the screen, for every trained surrogate and split."""
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
R=Path(__file__).resolve().parents[1]; D=R/'retraining/eval'; B=R/'model/baseline_preds'
REG=['S1_Excitation_Energy','S1_Oscillator_Strength','S1_Dominant_Omega','BS_Excitation_Energy','BS_Oscillator_Strength','BS_Dominant_Omega','EA','IP']
RUN={'published':123,'full_s124':123,'full_s125':123,'full_s126':123,'full_s127':123,'split_124':124,'split_125':125,'split_126':126,'split_127':127}
def bal(y,p): return np.mean([(p[y==c]==c).mean() for c in np.unique(y)])
def f1(y,p): return np.mean([2*((p==c)&(y==c)).sum()/max(1,(p==c).sum()+(y==c).sum()) for c in np.unique(y)])
def top(f,ct,y,yc,n=20):
    r=lambda v:(v-v.min())/(np.ptp(v)+1e-12); s=.5*r(-f)+.5*ct; o=np.lexsort((f,-s))[:n]; h=(yc==2)&(y<=np.quantile(y,.25)); return h[o].mean(),(yc[o]==2).mean(),y[o].mean()
rows=[]
for n,s in RUN.items():
    z=np.load(D/f'{n}.npz',allow_pickle=True); e=pd.read_csv(B/f's{s}_ExtraTrees__80_descriptors_.csv').set_index(['A','B']).loc[[tuple(t) for t in z['pair']]]
    er=e[['p|'+c for c in REG]].to_numpy(); ec=e['p|S1_Character'].to_numpy(int); off=1-int(z['ym'].min()) ; ym=z['ym'][:,0]+off; sc=z['pm'][:,0].argmax(1)+1
    for k in ('val','test'):
        q=z['split']==k; y=z['yr'][q]; g={}
        for m,pr,pc in (('surr',z['reg'][q],sc[q]),('ET',er[q],ec[q])):
            t=top(pr[:,1],(pc==2)*1.,y[:,1],ym[q])
            g.update({f'{m}_f_mae':abs(pr-y)[:,1].mean(),f'{m}_f_rho':spearmanr(pr[:,1],y[:,1])[0],f'{m}_acc':(pc==ym[q]).mean(),f'{m}_bal':bal(ym[q],pc),f'{m}_F1':f1(ym[q],pc),f'{m}_hit':t[0],f'{m}_ftop':t[2],f'{m}_mae':abs(pr-y).mean()})
        rows.append(dict(run=n,split=s,part=k,n=q.sum(),**g))
d=pd.DataFrame(rows); d.to_csv('screen_properties.csv',index=False)
for a,b in (('f_mae',-1),('f_rho',1),('acc',1),('bal',1),('F1',1),('hit',1),('ftop',-1),('mae',-1)):
    x=(d['surr_'+a]-d['ET_'+a])*b; print(f'\n{a}: surrogate better in {(x>0).sum()} of {len(x)}, equal {(x==0).sum()}'); print(d.pivot(index='part',columns='run',values='surr_'+a).round(3).to_string()); print(d.pivot(index='part',columns='run',values='ET_'+a).round(3).to_string())
