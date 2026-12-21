"""Regenerate technical report with python report.py https://github.com/owner/repo"""
import sys
from pathlib import Path
import pandas as pd
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from PIL import Image
URL=sys.argv[1] if len(sys.argv)>1 else Path('repository.txt').read_text().strip()
R=Path('results')
a,b=pd.read_csv(R/'comparison.csv').to_dict('records')
u,v=[pd.read_csv(R/(s+'.csv')) for s in ('baseline','adapted')]
counts=pd.read_csv('counts.csv')
log=pd.read_csv('runs/adapt/results.csv')
log.columns=log.columns.str.strip()
c=Canvas('F2023376154_Report.pdf',pagesize=(595,842))
c.setTitle('Small object detection with YOLOv8n | AI 375')
c.setAuthor('Abdul Quddus')
ink='#142C46';teal='#00796D';slate='#43596D'
def txt(x,y,s,size=11,color=ink,bold=False):
    c.setFillColor(HexColor(color));c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
    c.drawString(x,842-y,str(s))
def box(x,y,w,h,color):
    c.setFillColor(HexColor(color));c.rect(x,842-y-h,w,h,stroke=0,fill=1)
def start(n,t):
    box(0,0,595,7,teal)
    txt(40,39,'AI 375    /    COMPUTER VISION                                      ASSIGNMENT 02',10,teal,True)
    txt(40,84,t,25,ink,True)
    box(40,794,515,1,'#C2D1D9')
    txt(40,815,'Abdul Quddus     /     F2023376154                                     UMT Lahore',9,slate)
    txt(520,815,f'0{n} / 05',9,teal,True)
def para(y,s):
    for line in simpleSplit(s,'Helvetica',11.5,508):
        txt(40,y,line,11.5,slate);y+=16
    return y
def head(y,s):txt(40,y,s,14,teal,True)
def table(y,items,xs=(49,250,368,461),h=23):
    for i,row in enumerate(items):
        box(40,y,515,h,ink if i==0 else ('#EAF2F4' if i%2 else '#F7FAFB'))
        for x,z in zip(xs,row):txt(x,y+h*.68,z,10,'#FFFFFF' if i==0 else ink,i==0)
        y+=h
def pic(p,x,y,w,h):
    c.drawImage(str(p),x,842-y-h,w,h,preserveAspectRatio=True,anchor='c')
def end():c.showPage()
start(1,'Small object detection with YOLOv8n')
txt(40,110,'VisDrone 2019 DET    /    Pretrained baseline and fine-tuned model',14,slate)
txt(40,137,'Abdul Quddus    |    F2023376154    |    University of Management and Technology',11,ink,True)
head(179,'Research question')
para(202,'Can a short fine-tuning run help YOLOv8n detect people and cars in aerial images? The experiment measures both overall detection quality and recall for small objects. A separate crowded-scene analysis checks whether the same pattern holds when many targets share a frame.')
head(281,'Dataset and split design')
table(299,[['Official source split','Images','People','Cars']]+[[label,len(g),g.person.sum(),g.car.sum()] for s,label in [('train','Train'),('val','Validation'),('test','Test-dev')] for g in [counts[counts.split==s]]])
para(417,'A seeded sample was drawn without replacement from each official split. The file split.txt records every selected image. All 204 identifiers are distinct. Training uses only train images. Validation guides checkpoint selection. Test-dev is reserved for the final comparison.')
head(494,'Class alignment and preprocessing')
para(518,'The COCO person category covers both VisDrone pedestrian and people labels (IDs 1 and 2). VisDrone car (ID 4) maps to COCO car. Keeping the original 80 output classes preserves pretrained weights. Both detectors are scored only on person and car. This is a two-class subset study, so the results do not describe all ten VisDrone categories.')
para(616,'The conversion removes unscored boxes and other categories, clips rectangles to the image, removes exact duplicates and writes normalized center coordinates, width and height. Empty images remain in the experiment. Predictions over ignored regions can still count as false positives.')
head(715,'Source code')
txt(40,739,URL,10,teal,True)
c.linkURL(URL,(40,98,555,116),relative=0)
end()
start(2,'Training and evaluation protocol')
head(126,'A controlled comparison')
para(151,'The baseline uses the original yolov8n.pt checkpoint. A second copy starts from those weights and adapts the neck and detection head while the first ten modules remain frozen. Both models receive square, letterboxed 384 x 384 inputs at test time.')
table(222,[['Setting','Value','Setting','Value'],['Epochs','6','Batch size','8'],['Optimizer','AdamW','Initial learning rate','0.001'],['Random seed','42','Warm-up','1 epoch'],['Device','CPU','Mosaic','Off']],(50,170,301,451))
head(374,'Training and validation losses')
pic(R/'loss.png',36,389,523,160)
head(587,'Scoring rules')
para(612,'Predictions are sorted by confidence and matched once to a ground-truth box of the same class. Precision and recall pool counts at confidence 0.15 and IoU 0.50. NMS uses IoU 0.70. Average precision uses a 0.001 score floor, at most 300 predictions per image and 101 interpolated recall points. The two classes receive equal weight in mAP.')
para(707,'Small means a ground-truth box below 1,024 square pixels in the original image. Crowded means at least 50 labeled people and cars combined. These definitions are specific to this analysis. Small-object recall uses the same matches as overall recall.')
end()
start(3,'Test results on 36 aerial images')
fields=[('Precision','precision'),('Recall','recall'),('mAP at IoU 0.50','AP50'),('mAP at IoU 0.50 to 0.95','mAP'),('Person AP50','person_AP50'),('Car AP50','car_AP50'),('Small-object recall','small_recall'),('Crowded-scene recall','crowd_recall'),('Mean confidence','confidence'),('Prediction time (ms)','ms'),('Frames per second','FPS')]
def row(name,k):
    n=2 if k in ('FPS','ms') else 4
    return [name,f'{a[k]:.{n}f}',f'{b[k]:.{n}f}',f'{b[k]-a[k]:+.{n}f}']
table(110,[['Measure','Baseline','Fine-tuned','Change']]+[row(*r) for r in fields],h=21)
pic(R/'performance.png',32,380,530,193)
head(606,'Detection counts at confidence 0.15')
table(621,[['Detector','Correct','False positives','Misses']]+[[s,*[int(m[k]) for k in ('TP','FP','FN')]] for s,m in [('Baseline',a),('Fine-tuned',b)]],(49,229,326,466))
para(721,'Confidence is the mean score of retained predictions, including errors. Latency measures one CPU prediction per decoded image after three warm-ups. It includes preprocessing and NMS. FPS is 1,000 divided by mean latency in milliseconds. Live camera speed can differ.')
end()
EXAMPLES=[2,6,26,31,34]
Path("examples.txt").write_text("".join(u.image[j]+"\n" for j in EXAMPLES))
start(4,'Five matched test scenes')
para(112,'Green shows annotations, blue shows baseline detections and amber shows fine-tuned detections. P denotes person and C denotes car. The full-resolution files in results/ show each confidence score.')
for x,label in zip([40,214,388],['Ground truth','Baseline','Fine-tuned']):txt(x,164,label,11,teal,True)
for i,j in enumerate(EXAMPLES):
    y=174+i*121
    name=u.image[j]
    for x,folder in zip([40,214,388],['truth','baseline','adapted']):
        pic(R/folder/name,x,y,166,94)
    txt(40,y+108,f'{name}    |    {u["gt"][j]} targets    |    Correct detections {u.tp[j]} to {v.tp[j]}    |    False positives {u.fp[j]} to {v.fp[j]}',9,slate)
end()
start(5,'What changed after fine-tuning?')
head(123,'More correct detections came with more false alarms')
para(145,'At the same confidence threshold, correct detections rose from 89 to 164 out of 1,393 targets. Recall increased from 6.4% to 11.8%, while precision fell from 56.7% to 34.7%. The 75 additional correct detections came with 241 more false positives. Cars accounted for 66 of the 75 extra correct detections. Person matches increased only from 27 to 36.')
head(245,'Small targets remained difficult')
para(268,'Of 911 small boxes, the baseline recovered four and the adapted model recovered 17. The increase is measurable, but 894 small objects still went undetected. A small shift in the corner of a tiny box can push its overlap below 0.50. Downscaling aerial scenes to 384 pixels also leaves very little detail for recognizing distant people.')
head(365,'Crowded scenes showed little improvement')
para(388,'Eight scenes contained at least 50 targets each. Matches increased from 31 to 35 out of 719, while false alarms increased from 22 to 46. Neither model correctly localized any of the 493 small targets in these scenes. In the 95-target example on page 4, false alarms rose from four to 20 without a single correct detection.')
head(486,'Validation and timing')
para(509,'Validation mAP50-95 rose from 0.0277 in epoch 1 to 0.1142 in epoch 6, which selected the final checkpoint. Validation box loss fell from 2.43 to 1.59. These trends show learning on this sample. CPU times came from one sequential run per model on a shared machine. Timing differences can reflect system load and the number of boxes processed.')
head(610,'Conclusion')
para(634,'For an operator reviewing candidate boxes, the adapted model locates more cars. For automatic alerts, the extra false alarms make the current threshold costly. A follow-up experiment should tune confidence on validation images and compare larger inputs or overlapping crops on the same held-out scenes. The small sample and single seed limit generalization.')
head(735,'Data and software')
for x,label,url in [(40,'VisDrone dataset','https://github.com/VisDrone/VisDrone-Dataset'),(205,'Raw DET mirror','https://huggingface.co/datasets/jeyanthangj2004/Visdrone-raw'),(370,'Ultralytics YOLO','https://github.com/ultralytics/ultralytics')]:
    txt(x,759,label,10,teal,True);c.linkURL(url,(x,78,x+130,97))
end()
c.save()
