from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
import csv
from pathlib import Path
base=Path(__file__).resolve().parent
pdf=Canvas(str(base/'cutoffs.pdf'),pagesize=(242,157),invariant=1)
pdf.setTitle('Two calibrated cutoffs on the average cosine scale')
def x(v):return 33+(v-.82)*196/.18
def y(v):return 32+(v-.385)*100/.095
def color(c):
 pdf.setFillColor(HexColor(c))
 pdf.setStrokeColor(HexColor(c))
dark='#17293A'
blue='#006D83'
red='#AA4221'
pdf.setFont('Helvetica',8)
pdf.setLineWidth(.45)
for i in range(39,48,2):
 v=i/100
 color('#CFDBDE')
 pdf.line(33,y(v),229,y(v))
 color(dark)
 pdf.drawRightString(29,y(v)-2.5,f'{v:.2f}')
for i in [82,86,90,94,98]:
 pdf.drawCentredString(x(i/100),21,str(i/100))
pdf.drawCentredString(130,7,'Length of mean audio embedding')
pdf.saveState()
pdf.translate(9,82)
pdf.rotate(90)
pdf.drawCentredString(0,0,'Average cosine')
pdf.restoreState()
rows=list(csv.DictReader((base/'cutoff_points.csv').open()))
a,m=[float(rows[0][key]) for key in ['avg_threshold','mean_threshold']]
pdf.setDash(2,2)
pdf.line(x(a/m),32,x(a/m),132)
pdf.setDash()
pdf.drawCentredString(x(a/m),135,'0.919')
pdf.setLineWidth(.9)
color(blue)
pdf.line(33,y(a),229,y(a))
pdf.drawString(35,y(a)+4,'Average')
color(red)
pdf.line(33,y(.82*m),229,y(m))
pdf.drawString(190,134,'Mean12')
for row in rows:
 u,v=x(float(row['norm'])),y(float(row['cosine']))
 if row['accept']=='Average':
  color(blue)
  pdf.circle(u,v,2,fill=1,stroke=0)
 else:
  color(red)
  pdf.rect(u-1.8,v-1.8,3.6,3.6,fill=1,stroke=0)
color(blue)
pdf.circle(22,149,2,fill=1,stroke=0)
pdf.drawString(28,146,'Average only (10)')
color(red)
pdf.rect(132,147,3.6,3.6,fill=1,stroke=0)
pdf.drawString(140,146,'Mean12 only (7)')
pdf.save()