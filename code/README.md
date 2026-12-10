# Defect detector comparison

Use the attached YOLO archive and review TSV. The repository keeps the supplied
notebook as a reference; `run_experiment.py` works directly with the attachment
layout, without Colab or Roboflow. The original images and labels are never
modified.

```sh
mkdir -p data/source
unzip /path/to/defect_frames_labeled_yolo.zip -d data/source
cp /path/to/label_review.tsv data/label_review.tsv
python3 -m venv .venv
. .venv/bin/activate
# Install matching PyTorch and torchvision builds for the installed NVIDIA driver first.
pip install -r requirements.txt
python run_experiment.py --output runs/paper --device 0
```

The default run requires CUDA. It uses the notebook's pretrained models, 50
epochs, 640-pixel input, batch 8, AdamW, FP32 and seed 42. If GPU memory is
insufficient, a smaller batch can be set for all models with `--batch`; the
actual batch is recorded. The standard Ultralytics pretrained checkpoints
are downloaded if missing. The best validation checkpoints are benchmarked
once on the same test split. Use a new output directory for each run.

```sh
python run_experiment.py --prepare-only --device cpu --output runs/audit
python run_experiment.py --smoke --device cpu --output runs/smoke
python -m unittest -v
```

The smoke run uses 16 frames per video, one epoch and 160-pixel input; its
numbers are **not** paper results. On CPU-only hosts, install matching CPU
builds of PyTorch and torchvision before the requirements.

## Review and split

- Review decisions apply to unique filenames. `label_corrections.csv` records
  changes and exclusions; edited rectangles are `class x0 y0 x1 y1` in
  360 × 202 review-image coordinates, fitted to the visible product rather
  than floor shadows. The generated `label_review.csv` lists every flagged
  frame with its decision and original/final YOLO boxes.
- Sort by original frame suffix per video, assign the first 70% of usable
  frames to training, next 15% to validation, and remainder to test. Omit
  eight retained frames between each pair of splits. The resulting split
  measures generalization to later portions of the **same** videos, not to
  unseen videos or products. Non-flagged labels have not been visually
  annotated; scores are agreement with curated auto-labels, not an
  independently hand-labeled test set.

## Evaluation

- Single-view class-aware NMS (IoU 0.70) versus four scale/flip views fused
  by class with WBF (IoU 0.55). RT-DETR uses explicit NMS so the baseline
  matches the notebook. The three-model ensemble is an additional row.
- Test EMA is causal: only same-class detections in the preceding consecutive
  frame of the same video may match, greedily one-to-one by IoU ≥ 0.50.
  Matched coordinates and scores use 70% current and 30% previous smoothed
  values. There is no carry-over after a missing index or video change,
  no future information and no insertion of detections. Compare each row
  with its unsmoothed counterpart, without tuning against test labels.
- COCO AP is class-averaged; precision and recall are macro-averaged at
  IoU 0.50 and confidence ≥ 0.25. Latency includes preprocessing,
  synchronized inference, and post-processing at batch one, after warmup
  and excluding JPEG decode, drawing and metric computation. FPS is
  reciprocal mean latency, not parallel throughput.
- `runs/paper/paper_results.zip` contains CSV, Markdown and LaTeX tables;
  split counts and manifest; the review audit; training curves and logs;
  example detections; best model checkpoints; and run metadata.
