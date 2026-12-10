import contextlib
import io
import time
from collections import Counter

import cv2
import numpy as np
import torch
from ensemble_boxes import weighted_boxes_fusion
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import batched_nms
from ultralytics import RTDETR

from dataset import CLASSES, read_boxes
from temporal import TemporalEMA

SCORE_FLOOR = 0.001
OPERATING_SCORE = 0.25
NMS_IOU = 0.70
WBF_IOU = 0.55
MAX_DETECTIONS = 100


def decode(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def predict_view(model, device, image, size, flip=False):
    rtdetr = isinstance(model, RTDETR)
    result = model.predict(
        source=cv2.flip(image, 1) if flip else image, imgsz=size, device=device,
        conf=SCORE_FLOOR, iou=NMS_IOU, max_det=300 if rtdetr else MAX_DETECTIONS,
        agnostic_nms=False, half=False, verbose=False,
    )[0]
    xyxy, scores, labels = result.boxes.xyxy, result.boxes.conf, result.boxes.cls.long()
    if rtdetr:
        keep = batched_nms(xyxy, scores, labels, NMS_IOU)[:MAX_DETECTIONS]
        xyxy, scores, labels = xyxy[keep], scores[keep], labels[keep]
    height, width = image.shape[:2]
    boxes = np.clip(xyxy.cpu().numpy() / [width, height, width, height], 0.0, 1.0)
    if flip:
        boxes[:, [0, 2]] = 1 - boxes[:, [2, 0]]
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return boxes[valid], scores.cpu().numpy()[valid], labels.cpu().numpy()[valid]


def predict_fused(models, device, image, size):
    low, high = (max(32, round(size * ratio / 32) * 32) for ratio in (0.75, 1.25))
    views = ((size, False), (low, False), (size, True), (high, True))
    boxes, scores, labels = zip(*(predict_view(model, device, image, scale, flip)
                                  for model in models for scale, flip in views))
    boxes, scores, labels = weighted_boxes_fusion(
        boxes, scores, labels, iou_thr=WBF_IOU, skip_box_thr=SCORE_FLOOR, conf_type="avg",
    )
    return boxes[:MAX_DETECTIONS], scores[:MAX_DETECTIONS], labels[:MAX_DETECTIONS].astype(np.int64)


def as_coco(dataset):
    obj = COCO()
    obj.dataset = dataset
    obj.createIndex()
    return obj


def coco_box(image, box, label):
    x0, y0, x1, y1 = box
    width, height = image["width"], image["height"]
    w, h = (x1 - x0) * width, (y1 - y0) * height
    return dict(image_id=image["id"], category_id=int(label) + 1,
                bbox=[x0 * width, y0 * height, w, h], area=w * h, iscrowd=0)


def ground_truth(root, frames):
    images, annotations = [], []
    for i, frame in enumerate(frames, start=1):
        name = frame["original"]
        height, width = decode(root / "test" / "images" / name).shape[:2]
        image = dict(id=i, width=width, height=height, file_name=name)
        images.append(image)
        for label, x, y, w, h in read_boxes((root / "test" / "labels" / name).with_suffix(".txt")):
            box = np.clip([x-w/2, y-h/2, x+w/2, y+h/2], 0, 1)
            annotations.append(dict(coco_box(image, box, label), id=len(annotations) + 1))
    with contextlib.redirect_stdout(io.StringIO()):
        return as_coco(dict(images=images, annotations=annotations,
                            categories=[dict(id=i + 1, name=name) for i, name in enumerate(CLASSES)]))


def compute_metrics(ground_truth, detections):
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = as_coco({**ground_truth.dataset, "annotations": detections})
        evaluator = COCOeval(ground_truth, coco_dt, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    counts = {cat: Counter() for cat in evaluator.params.catIds}
    iou_index = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, 0.50))[0])
    for entry in evaluator.evalImgs:
        if entry is None or list(entry["aRng"]) != evaluator.params.areaRng[0]:
            continue
        count = counts[entry["category_id"]]
        keep = ((np.asarray(entry["dtScores"]) >= OPERATING_SCORE)
                & ~entry["dtIgnore"][iou_index])
        count["tp"] += int(np.count_nonzero(entry["dtMatches"][iou_index, keep]))
        count["pred"] += int(np.count_nonzero(keep))
        count["gt"] += int(np.count_nonzero(~entry["gtIgnore"].astype(bool)))
    return {
        "mAP@0.5": float(evaluator.stats[1]),
        "mAP@0.5:0.95": float(evaluator.stats[0]),
        "Precision": float(np.mean([v["tp"] / max(v["pred"], 1) for v in counts.values()])),
        "Recall": float(np.mean([v["tp"] / max(v["gt"], 1) for v in counts.values()])),
    }


def add_detections(detections, metadata, predictions):
    boxes, scores, labels = predictions
    for box, score, label in zip(boxes, scores, labels):
        detections.append(dict(coco_box(metadata, box, label), id=len(detections) + 1, score=float(score)))


def draw_predictions(image, predictions):
    image = image.copy()
    height, width = image.shape[:2]
    for box, score, label in zip(*predictions):
        if score < OPERATING_SCORE:
            continue
        x0, y0, x1, y1 = np.rint(box * [width-1, height-1, width-1, height-1]).astype(int)
        color = (76, 200, 60) if label == 0 else (52, 52, 245)
        cv2.rectangle(image, (x0, y0), (x1, y1), color, 3)
        caption = f"{CLASSES[label]} {score:.2f}"
        cv2.putText(image, caption, (x0, max(20, y0-6)), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2)
    return image


def benchmark(predict, device, root, frames, truth, examples, example_dir):
    empty_image = np.zeros((truth.imgs[1]["height"], truth.imgs[1]["width"], 3), dtype=np.uint8)
    for _ in range(3):
        predict(empty_image)
    smoother = TemporalEMA()
    regular, temporal = [], []
    durations, temporal_durations = [], []
    for frame, metadata in zip(frames, truth.dataset["images"]):
        image = decode(root / "test" / "images" / frame["original"])
        if device != "cpu":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        predictions = predict(image)
        if device != "cpu":
            torch.cuda.synchronize(device)
        end = time.perf_counter()
        smoothed = smoother.update(frame["video"], frame["frame"], predictions)
        temporal_durations.append(time.perf_counter() - start)
        durations.append(end - start)
        add_detections(regular, metadata, predictions)
        add_detections(temporal, metadata, smoothed)
        if frame["original"] in examples:
            comparison = np.hstack([draw_predictions(image, row) for row in (predictions, smoothed)])
            if not cv2.imwrite(str(example_dir / frame["original"]), comparison):
                raise OSError(f"Could not write example {frame['original']}")

    rows = []
    for detections, elapsed in ((regular, durations), (temporal, temporal_durations)):
        seconds = float(np.mean(elapsed))
        rows.append(dict(compute_metrics(truth, detections), **{
            "Latency (ms/img)": 1000 * seconds, "FPS": 1 / seconds,
        }))
    return rows
