"""Finite check of the sufficient condition on the six-event loss grid."""
from itertools import product
from pathlib import Path
import json
r=json.loads((Path(__file__).parent/'results.json').read_text())
def errors(domain):
    return round(1800*(1-r['fidelity'][domain+'|ACT']['feasibility_agreement']))
f,m=errors('frozen'),errors('matched')
assert (f,m)==(459,155)
print('Errors corrected:',f-m,'to',f,'; introduced: 0 to',m)
# Each candidate may move one event and one alarm in either direction.
# Use integer counts with a common exposure and a two-alarm cap.
states=[(lv,lr,u,v) for lv,lr,u,v in product(range(7),range(7),range(5),range(5))
        if abs(lv-lr)<=1 and abs(u-v)<=1]
n=ties=0
for (x,y,a,b),(z,w,c,d) in product(states,repeat=2):
    if a+1>2: continue
    if c-1<=2 and z-x<=2:
        ties+=int(z-x==2 and y==w and d<=2)
        continue
    assert b<=2 and (d>2 or y<w)
    n+=1
assert ties>0
print('Sufficient-condition cases:',n,'; feasible boundary ties:',ties)
