from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from pathlib import Path
c=Canvas(str(Path(__file__).resolve().parents[1]/'Figures/workflow.pdf'),pagesize=(560,165))
c.setTitle('Paired replay and independent reference scoring')
def box(x,y,w,title,lines,col):
 c.setFillColor(HexColor('#f3f6f8'));c.rect(x,y,w,66,fill=1,stroke=0)
 c.setFillColor(HexColor(col));c.rect(x,y+47,w,19,fill=1,stroke=0)
 c.setFillColorRGB(1,1,1);c.setFont('Helvetica-Bold',9);c.drawString(x+6,y+53,title)
 c.setFillColor(HexColor('#162f41'));c.setFont('Helvetica',8.7)
 for i,l in enumerate(lines):
  assert c.stringWidth(l,'Helvetica',8.7)<w-8,l
  c.drawString(x+6,y+34-i*12,l)
def arrow(x,y):
 c.setStrokeColor(HexColor('#385269'));c.setLineWidth(1.2);c.line(x,y,x+18,y);c.line(x+13,y+3,x+18,y);c.line(x+13,y-3,x+18,y)
navy='#193d5c';teal='#006c67'
box(1,97,167,'Reference record',['Retain all recorded channels.','Fit six monitors on normal data.','Calibrate reference thresholds.'],navy)
box(195,97,167,'Reference assessment',['Score every candidate at its','original threshold. Keep these','outcomes out of selection.'],navy)
box(389,97,169,'Evaluate the chosen monitor',['Compare with the best feasible','reference monitor. Count violations','and abstentions separately.'],navy)
box(1,2,167,'Partial replay',['Keep the other channels fixed.','Reconstruct context C with PERS,','OL, SYNC, ACT or ACT+RES.'],teal)
box(195,2,167,'Replay calibration',['Reuse the reference thresholds','or recalibrate on normal replay.','Keep fitted monitors fixed.'],teal)
box(389,2,169,'Select on replay',['Nominal, vote, MMR or QMR.','Optional gate and calibrated bound','use separate development blocks.'],teal)
for x in [172,366]:
 for y in [35,130]:arrow(x,y)
c.line(474,69,474,95);c.line(471,90,474,95);c.line(477,90,474,95)
c.setFont('Helvetica',8);c.drawString(480,79,'Monitor ID')
c.line(83,96,83,70);c.line(80,75,83,70);c.line(86,75,83,70);c.drawString(90,79,'Same block')
c.save()
