"""Average of k of the five surrogates (principal split, seeds 123-127) against the tuned extra-trees baseline of Supplementary Table 11."""
import itertools, sys; sys.argv=['x']
exec(open('compare_screen_properties.py').read().split('rows=[]')[0])
Z=[np.load(D/f'{n}.npz',allow_pickle=True) for n in list(RUN)[:5]]; z=Z[0]; assert all((k['pair']==z['pair']).all() for k in Z)
tr=pd.read_csv(R/'model/surrogate_predictions.csv'); sd=tr[tr.partition=='train'][['y|'+c for c in REG]].std(ddof=0).to_numpy()
e=pd.read_csv(B/'s123_ExtraTrees__80_descriptors_.csv').set_index(['A','B']).loc[[tuple(t) for t in z['pair']]]; er=e[['p|'+c for c in REG]].to_numpy()
CL=['S1_Character','BS_Character','AB+AB_AA+BB','AB+AB+A_AB+AA+B','AB+AB+B_AB+BB+A']; ec=e[['p|'+c for c in CL]].to_numpy(int); yc=np.c_[z['ym'],z['yb']].astype(int)
def pred(ix):
    pm=np.mean([Z[i]['pm'] for i in ix],0).argmax(-1)+1; pb=(np.mean([Z[i]['pb'] for i in ix],0)>=.5).astype(int); return np.mean([Z[i]['reg'] for i in ix],0),np.c_[pm,pb]
def ev(r,c,q):
    y=z['yr'][q]; t=top(r[q][:,1],(c[q][:,0]==2)*1.,y[:,1],yc[q][:,0]); a=abs(r[q]-y)
    return dict(MAE=a.mean(),MAE_SD=(a/sd).mean(),acc=(c[q]==yc[q]).mean(),f_mae=a[:,1].mean(),f_rho=spearmanr(r[q][:,1],y[:,1])[0],S1acc=(c[q][:,0]==yc[q][:,0]).mean(),S1bal=bal(yc[q][:,0],c[q][:,0]),hit20=t[0],ct20=t[1],f20=t[2])
A_,B_=z['pair'].T; W=np.array([np.bincount(r,minlength=76) for r in np.random.default_rng(0).integers(0,76,(4000,76))]); out=[]
for k in ('val','test'):
    q=z['split']==k; out.append(dict(part=k,model='extra trees',**ev(er,ec,q)))
    for n in range(1,6): x=pd.DataFrame([ev(*pred(ix),q) for ix in itertools.combinations(range(5),n)]); out.append(dict(part=k,model=f'mean of {n} surrogates',**x.mean()))
    r=pred(range(5))[0]; w=W[:,A_[q]]*W[:,B_[q]]; w=w[w.sum(1)>0]
    for l,s in (('raw',1),('per SD',sd)): d=((abs(r-z['yr'])-abs(er-z['yr']))/s)[q].mean(1); b=w@d/w.sum(1); print(k,'5-model mean minus extra trees',l,f'{d.mean():+.4f} [{np.percentile(b,2.5):+.4f},{np.percentile(b,97.5):+.4f}]')
    print(k,'per endpoint 5-mean',abs(r-z['yr'])[q].mean(0).round(3),'ET',abs(er-z['yr'])[q].mean(0).round(3))
o=pd.DataFrame(out); o.to_csv('ensemble.csv',index=False); print(o.to_string()); o.to_csv("ensemble_full.csv",index=False,float_format="%.8f")
