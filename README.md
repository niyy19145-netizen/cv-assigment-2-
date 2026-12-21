# Small object detection with YOLOv8n

**Abdul Quddus · F2023376154 · AI 375 · UMT Lahore**

[Technical report](F2023376154_Report.pdf) · [Notebook](CV_Assignment_2.ipynb) · [Reproduction instructions](README.txt) · [Fine-tuned weights](best.pt)

## VisDrone 2019 DET

A controlled comparison of people and cars on 36 held-out test-dev scenes. Training used 144 images and validation used 24. Both models use 384 × 384 inputs.

| Measure | COCO baseline | Fine-tuned |
|---|---:|---:|
| Precision | 0.5669 | 0.3467 |
| Recall | 0.0639 | 0.1177 |
| mAP50 | 0.0843 | 0.1196 |
| mAP50–95 | 0.0410 | 0.0555 |
| Small-object recall | 0.0044 | 0.0187 |
| Crowded-scene recall | 0.0431 | 0.0487 |
| CPU latency (ms) | 360.3764 | 597.5596 |
| FPS | 2.7749 | 1.6735 |

![Detection scores](results/performance.png)

## Matched scenes

Left to right, each row shows labels, baseline and fine-tuned predictions. P means person and C means car.

![Examples](results/examples.png)

## Reproduce

Install the packages in `requirements.txt` with Python 3.12. Run the following in a separate working copy to preserve saved outputs.

```bash
python download.py
python train.py
python evaluate.py
python check.py
```

For a local webcam, run `python demo.py` and press Q to exit. See [README.txt](README.txt) for detailed setup, data sources and scoring rules.
