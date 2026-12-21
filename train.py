"""AI 375 | Abdul Quddus | F2023376154. Run from project root."""
from pathlib import Path
import os, shutil, csv
os.environ['YOLO_OFFLINE']='true'
os.environ['OMP_WAIT_POLICY']='PASSIVE'
from PIL import Image
import yaml,torch
from ultralytics import YOLO
import ultralytics.utils.torch_utils as tu
tu.NUM_THREADS=2
SIZE=384
CLASSES=[0,2]
def prepare(names):
    data=Path('data')
    seen=set()
    counts=[]
    for f in Path('split.txt').read_text().splitlines():
        src=Path('raw')/f
        split=f.split('/')[0].split('DET-')[1].split('-')[0]
        assert src.stem not in seen
        seen.add(src.stem)
        dest=data/'images'/split/src.name
        label=data/'labels'/split/(src.stem+'.txt')
        for p in (dest,label):p.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dest)
        W,H=Image.open(src).size
        boxes=set()
        for row in csv.reader(open(src.parent.parent/'annotations'/label.name)):
            if not row:continue
            x,y,w,h,score,c=map(int,row[:6])
            if score<=0 or c not in (1,2,4):continue
            a,b=max(0,x),max(0,y)
            u,v=min(W,x+w),min(H,y+h)
            if u<=a or v<=b:continue
            boxes.add((2 if c==4 else 0,(a+u)/(2*W),(b+v)/(2*H),(u-a)/W,(v-b)/H))
        label.write_text(''.join(' '.join(map(str,r))+'\n' for r in sorted(boxes)))
        counts.append([split,src.name,*[sum(r[0]==c for r in boxes) for c in CLASSES]])
    with open('counts.csv','w',newline='') as out:
        csv.writer(out).writerows([['split','filename','person','car']]+counts)
    cfg=dict(path=str(data.resolve()),train='images/train',val='images/val',test='images/test',names=names)
    Path('visdrone.yaml').write_text(yaml.safe_dump(cfg))
if __name__=='__main__':
    torch.set_num_threads(2)
    model=YOLO('yolov8n.pt')
    prepare(model.names)
    model.train(data='visdrone.yaml',epochs=6,batch=8,imgsz=SIZE,device='cpu',workers=0,
        optimizer='AdamW',lr0=0.001,seed=42,freeze=10,amp=False,mosaic=0,close_mosaic=0,
        warmup_epochs=1,project=str(Path('runs').resolve()),name='adapt',exist_ok=True,
        plots=False,cache='ram',save=True)
    shutil.copyfile('runs/adapt/weights/best.pt','best.pt')
