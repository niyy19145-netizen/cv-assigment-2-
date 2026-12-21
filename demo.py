"""Run locally with a camera. Press Q to exit. Record the live window yourself."""
import os,time,argparse
os.environ['YOLO_OFFLINE']='true'
import cv2
from ultralytics import YOLO
parser=argparse.ArgumentParser()
parser.add_argument('--source',default='0',help='webcam number or live stream URL')
parser.add_argument('--conf',type=float,default=.15)
args=parser.parse_args()
model=YOLO('best.pt')
cam=cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
if not cam.isOpened():raise SystemExit('Camera unavailable. Allow camera access or try --source 1.')
fps=0
try:
    while True:
        start=time.perf_counter()
        ok,frame=cam.read()
        if not ok:break
        out=model.predict(frame,imgsz=384,rect=False,conf=args.conf,classes=[0,2],verbose=False)[0].plot()
        current=1/max(time.perf_counter()-start,1e-6)
        fps=.9*fps+.1*current if fps else current
        cv2.rectangle(out,(0,0),(365,34),(36,29,16),-1)
        cv2.putText(out,f'YOLOv8n  |  F2023376154  |  {fps:.1f} FPS',(9,23),0,.58,(255,255,255),2)
        cv2.imshow('Abdul Quddus - VisDrone',out)
        if cv2.waitKey(1)&255 in (27,ord('q')):break
finally:
    cam.release()
    cv2.destroyAllWindows()
