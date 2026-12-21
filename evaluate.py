"""Evaluate on the same manifest. All coordinates refer to the original images."""
from train import *
import time,json
import numpy as np
import pandas as pd
from PIL import ImageDraw,ImageFont
from matplotlib import pyplot as plt
OUT=Path('results')
OUT.mkdir(exist_ok=True)
CUT=.15
def matches(g,p,t):
    used=set()
    for box in p:
        xy=np.maximum(g[:,:2],box[:2])
        wh=np.maximum(0,np.minimum(g[:,2:4],box[2:4])-xy)
        inter=wh.prod(1)
        iou=inter/((g[:,2:4]-g[:,:2]).prod(1)+(box[2:4]-box[:2]).prod()-inter+1e-9)
        ok=[j for j in np.argsort(-iou) if iou[j]>=t and g[j,5]==box[5] and j not in used]
        j=int(ok[0]) if ok else -1
        if j>=0:used.add(j)
        yield j
def ap(rows,c,t):
    scores=[]
    n=0
    for g,p in rows:
        n+=sum(g[:,5]==c)
        scores.extend((b[4],j>=0) for b,j in zip(p,matches(g,p,t)) if b[5]==c)
    hits=np.array([h for _,h in sorted(scores,key=lambda x:-x[0])])
    tp=hits.cumsum()
    prec=tp/np.arange(1,len(tp)+1)
    return np.mean([prec[tp>=r*n].max(initial=0.) for r in np.linspace(0,1,101)]) if n else np.nan
def overlay(src,boxes,col,gt=False):
    im=Image.open(src).convert('RGB')
    d=ImageDraw.Draw(im)
    size=max(11,im.width//95)
    font=ImageFont.load_default(size=size)
    for x,y,u,v,s,c in boxes:
        if s<CUT:continue
        d.rectangle((x,y,u,v),outline=col,width=max(2,size//7))
        txt=('P' if c==0 else 'C')+('' if gt else f' {s:.2f}')
        pos=(min(x,im.width-d.textlength(txt,font=font)-3),max(0,y-size-4))
        d.rectangle(d.textbbox(pos,txt,font=font),fill=col)
        d.text(pos,txt,fill='black',font=font)
    return im
def evaluate(tag,weights,col):
    model=YOLO(weights)
    def detect(img):
        return model.predict(img,classes=CLASSES,conf=.001,iou=.7,rect=False,imgsz=SIZE,
            device='cpu',verbose=False,max_det=300)[0]
    for _ in range(3): detect(np.zeros((SIZE,SIZE,3),dtype=np.uint8))
    rows=[];stats=[];preds={}
    for src in sorted(Path('data/images/test').glob('*.jpg')):
        im=Image.open(src).convert('RGB')
        W,H=im.size
        gt=[]
        for line in (Path('data/labels/test')/(src.stem+'.txt')).read_text().splitlines():
            c,x,y,w,h=map(float,line.split())
            gt.append([(x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H,1,c])
        g=np.array(gt).reshape(-1,6)
        start=time.perf_counter()
        r=detect(im)
        ms=(time.perf_counter()-start)*1000
        p=r.boxes.data.cpu().numpy().astype(float)
        p=p[np.argsort(-p[:,4])]
        rows.append((g,p))
        preds[src.name]=p.tolist()
        q=p[p[:,4]>=CUT]
        hit=[j for j in matches(g,q,.5) if j>=0]
        small=(g[:,2:4]-g[:,:2]).prod(1)<1024
        stats.append(dict(image=src.name,gt=len(g),tp=len(hit),fp=len(q)-len(hit),fn=len(g)-len(hit),
          small=small.sum(),small_tp=small[hit].sum(),ms=ms,confidence_sum=q[:,4].sum(),
          people=(g[:,5]==0).sum(),people_tp=(g[hit,5]==0).sum()))
        for folder,boxes,color in [(tag,q,col),('truth',g,'#54f296')]:
            (OUT/folder).mkdir(exist_ok=True)
            overlay(src,boxes,color,folder=='truth').save(OUT/folder/src.name,quality=91)
    (OUT/(tag+'.json')).write_text(json.dumps(preds))
    df=pd.DataFrame(stats)
    df.to_csv(OUT/(tag+'.csv'),index=False)
    a=df.sum(numeric_only=True)
    aps=np.array([[ap(rows,c,t) for t in np.arange(10)*.05+.5] for c in CLASSES])
    crowd=df[df['gt']>=50].sum(numeric_only=True)
    return dict(model=tag,precision=a.tp/max(1,a.tp+a.fp),recall=a.tp/a['gt'],AP50=aps[:,0].mean(),
      mAP=aps.mean(),person_AP50=aps[0,0],car_AP50=aps[1,0],ms=df.ms.mean(),FPS=1000/df.ms.mean(),
      TP=a.tp,FP=a.fp,FN=a.fn,small_recall=a.small_tp/a.small,crowd_recall=crowd.tp/crowd['gt'],
      confidence=a.confidence_sum/max(1,a.tp+a.fp))
def graphs(df):
    plt.style.use('seaborn-v0_8-whitegrid')
    cols=['#3464b0','#008476']
    fig,ax=plt.subplots(figsize=(9,3.25))
    x=np.arange(6)
    for i,(_,r) in enumerate(df.iterrows()):
        bars=ax.bar(x+(i-.5)*.37,r[['precision','recall','AP50','mAP','small_recall','crowd_recall']],.35,color=cols[i],label=r.model)
        ax.bar_label(bars,fmt='%.2f',fontsize=9)
    ax.set_xticks(x,['Precision','Recall','mAP50','mAP50–95','Small recall','Crowd recall'])
    ax.set_ylim(0,1.18);ax.legend(ncol=2,loc='upper right')
    fig.tight_layout();fig.savefig(OUT/'performance.png',dpi=180)
    log=pd.read_csv('runs/adapt/results.csv')
    log.columns=log.columns.str.strip()
    fig,axs=plt.subplots(1,3,figsize=(10,3))
    for ax,k,title in zip(axs,['box','cls','dfl'],['Bounding box','Classification','Distribution focal']):
        for color,s in zip(cols,['train','val']):
            ax.plot(log.epoch,log[f'{s}/{k}_loss'],'o-',color=color,label=s)
        ax.set_title(title);ax.set_xlabel('Epoch');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'loss.png',dpi=180)
if __name__=='__main__':
    torch.set_num_threads(2)
    df=pd.DataFrame([evaluate('baseline','yolov8n.pt','#76beff'),evaluate('adapted','best.pt','#ffba57')])
    df.to_csv(OUT/'comparison.csv',index=False)
    print(df.to_string(index=False));graphs(df)
