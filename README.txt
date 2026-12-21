AI 375 | Computer Vision | Assignment 2
Small object detection with YOLOv8n on VisDrone
Abdul Quddus | F2023376154 | UMT Lahore
https://github.com/niyy19145-netizen/cv-assigment-2-

START HERE
Read F2023376154_Report.pdf. The trained model is best.pt, and the original
COCO model is yolov8n.pt. No retraining is required for the live demo.
All commands below run from the extracted project directory.

WINDOWS SETUP (Command Prompt, Python 3.12)
  py -3.12 -m venv .venv
  .venv\Scripts\activate.bat
  python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
  python -m pip install -r requirements.txt

LIVE DEMO
  python demo.py
Point the webcam at a scene with people or cars. Show the live window,
including boxes, names, scores and FPS. Press Q or Esc to exit.
Try python demo.py --source 1 for another camera. Use --source "STREAM_URL"
for an authorized live feed. Record 15–20 seconds of the actual window.
The script opens a live preview. It does not record a video.

REPRODUCTION
The experiment ran on Linux x86-64, AMD EPYC 7763 CPU, Python 3.12.16,
PyTorch 2.7.1+cpu, torchvision 0.22.1+cpu. See requirements.txt.
For a fresh run use a separate copy to preserve the original outputs.
  python download.py
  python train.py
  python evaluate.py
  python report.py
The download step skips files already in raw/. To re-evaluate supplied weights
without training, replace python train.py with the following single command:
  python -c "from train import *; prepare(YOLO('yolov8n.pt').names)"
The report uses the saved CSVs, figures and the written analysis of the
submitted run. Review its narrative if rerunning with different results.
Run times and floating-point outcomes can vary by machine and software build.

DATA AND PREPROCESSING
VisDrone2019-DET https://github.com/VisDrone/VisDrone-Dataset
Raw mirror https://huggingface.co/datasets/jeyanthangj2004/Visdrone-raw
Images are sampled separately from sorted train, val and test-dev lists
using random.Random(42).sample for each split. See split.txt for exact paths.
144 train / 24 validation / 36 test-dev. counts.csv gives per-image totals.
IDs 1 and 2 become person (0), ID 4 becomes car (2). Keep score > 0.
Clip to image bounds, discard invalid or duplicate boxes and normalize xywh.
Retain the 80-class output layer for transfer. Filter inference to IDs 0,2.
Other categories and ignored areas have no targets. This experimental protocol
is distinct from the official VisDrone leaderboard evaluation.

TRAINING AND OUTPUTS
YOLOv8n, 384 square, 6 epochs, batch 8, AdamW, initial LR 0.001, seed 42.
Freeze modules 0–9, disable mosaic and AMP. Validation fitness selects best.pt.
runs/adapt/args.yaml and results.csv contain settings and epoch history.
train.py regenerates the local dataset YAML. Paths in the saved run refer
to the training machine. The training set alone supplies gradient updates.
results/comparison.csv contains overall metrics, with mAP meaning mAP50–95.
results/baseline.csv and adapted.csv give counts and timings per image.
The matching JSONs store [x1,y1,x2,y2,confidence,class] in pixels.
truth/, baseline/ and adapted/ in results/ hold corresponding test images.
P = person, C = car. Display and P/R threshold 0.15, matching IoU 0.50.
AP uses 101-point interpolation, thresholds 0.50 to 0.95 in steps of 0.05,
minimum confidence 0.001, NMS IoU 0.70 and up to 300 predictions per image.
Small = original area < 32 x 32 px. Crowded = at least 50 retained targets.
CPU latency includes prediction preprocessing, forward pass and NMS after
three warmups. FPS = 1000 / average ms. Camera and drawing costs are excluded.

CREDITS
Dataset and annotations belong to the VisDrone authors. Observe their usage
terms. Initial checkpoint and training library from Ultralytics.
https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt
https://github.com/ultralytics/ultralytics
The supplied demo informed the project organization. Measurements and images
in this package come from the subset experiment described above.
