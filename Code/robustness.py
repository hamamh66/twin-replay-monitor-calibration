"""Post hoc checks from saved outcomes. Run with NumPy and paired_analysis.py."""
import json
from pathlib import Path
import numpy as np
import paired_analysis as p
base=Path(__file__).resolve().parent
j=json.loads((base/'paired_calibration.json').read_text())
z=np.load(base/'block_outcomes.npz',allow_pickle=False)
test=[{k:z[k][i] for k in ('ref','D','N','twin','twin_matched')} for i in range(200,300)]
rng=np.random.default_rng(20261213)
idx=rng.integers(0,100,(20000,100))
diff={}; costs={}; excess={}
for d,k in p.KEY.items():
    qs=j['displaced_nominal'][d]['q_star']
    choices=[p.decide(r,2,.5,k) for r in test]
    q=np.array([p.block_cost(x['q'][qs][0],r,.5,1,1)[0] for x,r in zip(choices,test)])
    for v,label in enumerate(p.SCEN):
        stream=[r[k][2,v] for r in test]
        ids=[p.pick(t[:,0],t[:,1],p.feasible(t[:,1],r['D'],.5)) for t,r in zip(stream,test)]
        det=[p.block_cost(i,r,.5,1,1) for i,r in zip(ids,test)]
        y=np.array([t[0] for t in det])
        assert np.isclose((q-y).mean(),j['displaced_nominal'][d]['scenarios'][label]['qmr_minus_nominal'])
        if v: diff[d+' '+label]=q-y
        else:
            excess[d]=np.array([int(r['ref'][i,1]-np.floor(.5*r['D']+1e-9)) if t[1]=='violation' else 0 for r,i,t in zip(test,ids,det)])
            costs[d]=y-np.array([t[1]=='violation' for t in det])
assert len(diff)==12
est=np.array([v.mean() for v in diff.values()])
dev=np.max(np.abs(np.stack([x[idx].mean(1) for x in diff.values()],1)-est),axis=1)
radius=float(np.quantile(dev,.95))
out={'radius':radius,'simultaneous':{k:[x-radius,x,x+radius] for k,x in zip(diff,est)}}
# Replace the flat violation charge by one unit per onset above the integer cap.
s=costs['frozen']-costs['matched']+excess['frozen']-excess['matched']
omit=excess['frozen']==0
out['severity']={'mean':s.mean(),'interval':np.quantile(s[idx].mean(1),[.025,.975]).tolist(),'omit_frozen_violation':s[omit].mean(),'totals':{d:int(v.sum()) for d,v in excess.items()}}
# Separate family of three reconstruction contrasts.
def matched_cost(m):
    return np.array([p.block_cost(p.decide(r,m,.5,'twin_matched')['nom'],r,.5,1,1)[0] for r in test])
act=matched_cost(2)
rc={name:matched_cost(m)-act for m,name in enumerate(p.METHODS) if m!=2}
radius2=float(np.quantile(np.max(np.abs(np.stack([x[idx].mean(1)-x.mean() for x in rc.values()],1)),axis=1),.95))
out['reconstruction']={k:[x.mean()-radius2,x.mean(),x.mean()+radius2] for k,x in rc.items()}
for k,x in rc.items(): assert np.isclose(x.mean(),j['reconstruction_contrasts'][k+' - ACT']['mean'])
(base/'robustness.json').write_text(json.dumps(out,indent=2))
print(out['reconstruction'])
