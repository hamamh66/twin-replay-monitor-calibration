"""Reproduce the post hoc cost sensitivity from the full Net3 summary."""
import json, csv, math
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
root=Path(__file__).resolve().parents[1]
r=json.loads((root/'Code/results.json').read_text())
assert r['split']==dict(tune=100,calib=100,test=100)
assert r['testbed']['events']==1800 and r['testbed']['identity_control']
def totals(d):
    n=d['n']
    rec=round(d['recommended']*n)
    v=round(d['violation']*n)
    m=round(6*d['regret']*(rec-v))
    assert n==100 and math.isclose((m/6+v)/rec,d['loss'],abs_tol=1e-9)
    return m,v,n-rec
for d in r["fixed"].values(): totals(d)
rows=[]
for name in ['OL','SYNC','ACT','ACT+RES']:
    f,h=[totals(r['decisions'][domain+'|'+name]['nom']) for domain in ['frozen','matched']]
    gain=(f[0]-h[0])/6
    dv=h[1]-f[1]
    da=h[2]-f[2]
    rows.append([name,*f,*h,gain,dv,da,(gain-da)/dv])
    print(name,f,h,'break-even at unit abstention cost:',(gain-da)/dv)
with (root/'Code/calibration_costs.csv').open('w',newline='') as stream:
    w=csv.writer(stream)
    w.writerow('method frozen_excess_events frozen_violations frozen_abstentions matched_excess_events matched_violations matched_abstentions regret_sum_saved extra_violations extra_abstentions crossover'.split())
    w.writerows(rows)
for z in r['certificate']['rows']:
    count=round(z['n_calib']*z['violation_calib'])
    finite=math.ceil((z['n_calib']+1)*(1-z['delta']))<=z['n_calib']-count
    assert finite==(z['q_hat'] is not None)
    if finite: assert z['coverage']>=1-z['delta']
c=Canvas(str(root/'Figures/calibration_cost.pdf'),pagesize=(334,350))
c.saveState(); c.translate(0,132)
c.setTitle('Calibration cost sensitivity')
X=lambda x:40+69*x
Y=lambda y:107+4.8*y
c.setFont('Helvetica',9)
for y in [-15,-10,-5,0,5,10,15]:
    c.setStrokeColor(HexColor('#a0acb7' if y==0 else '#e1e6ea'))
    c.line(40,Y(y),316,Y(y));c.drawRightString(34,Y(y)-3,str(y))
for x in range(5):c.drawCentredString(X(x),19,str(x))
c.drawCentredString(178,5,'Penalty per budget violation (abstention cost = 1)')
c.drawString(39,205,'Cost saved by matched calibration per 100 test blocks')
for i,(name,*row) in enumerate(rows):
    gain,v,a,cross=row[-4:]
    col=HexColor(['#aa4b11','#007765','#21499a','#803a86'][i])
    c.setStrokeColor(col);c.setFillColor(col);c.setLineWidth(1.6)
    c.setDash([[],[5,2],[2,2],[7,2,1,2]][i])
    c.line(X(0),Y(gain-a),X(4),Y(gain-a-4*v))
    c.circle(X(cross),Y(0),2.4,fill=1,stroke=0)
    c.setFont('Helvetica-Bold',9);c.drawString([40,98,171,226][i],189,name+'  %.2f'%cross)
c.restoreState()
data=json.loads((root/'Code/paired_calibration.json').read_text())['decisions']
c.setFillColor(HexColor('#193d5c')); c.setFont('Helvetica-Bold',9)
c.drawString(4,112,'Break-even penalty and conditional 95% bootstrap interval')
xpos=lambda u:60+11*u
c.setFont('Helvetica',8)
for u in range(0,15,2):
    c.setStrokeColor(HexColor('#dddfe2'));c.setLineWidth(.5)
    c.line(xpos(u),26,xpos(u),103);c.drawCentredString(xpos(u),15,str(u))
for i,(name,*_) in enumerate(rows):
    v=data[name]['break_even'];lo,hi=v['ci'];pt=v['point']
    y=94-i*19
    col=HexColor(['#aa4b11','#007765','#21499a','#803a86'][i])
    c.setStrokeColor(col);c.setFillColor(col);c.setLineWidth(1.5)
    c.line(xpos(lo),y,xpos(hi),y);c.circle(xpos(pt),y,2.6,stroke=0,fill=1)
    for u in (lo,hi):c.line(xpos(u),y-3,xpos(u),y+3)
    c.setFont('Helvetica-Bold',8);c.drawString(4,y-3,name)
    c.setFont('Helvetica',8);c.drawString(221,y-3,f'{pt:.2f}  [{lo:.2f}, {hi:.2f}]')
c.save()
