import numpy as np

TEMPORAL_IOU = 0.50
CURRENT_WEIGHT = 0.70


class TemporalEMA:
    def __init__(self):
        self.key = None
        self.previous = None

    def update(self, video, frame, predictions):
        boxes, scores, labels = predictions
        if self.key == (video, frame - 1) and len(boxes) and len(self.previous[0]):
            prior_boxes, prior_scores, prior_labels = self.previous
            boxes, scores = boxes.copy(), scores.copy()
            lo = np.maximum(boxes[:, None, :2], prior_boxes[None, :, :2])
            hi = np.minimum(boxes[:, None, 2:], prior_boxes[None, :, 2:])
            intersection = np.prod(np.maximum(hi - lo, 0), axis=2)
            area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
            prior_area = np.prod(prior_boxes[:, 2:] - prior_boxes[:, :2], axis=1)
            iou = intersection / (area[:, None] + prior_area[None, :] - intersection)
            current, previous = np.where((iou >= TEMPORAL_IOU) & (labels[:, None] == prior_labels))
            used_current, used_previous = set(), set()
            for idx in np.argsort(-iou[current, previous], kind="stable"):
                i, j = current[idx], previous[idx]
                if i in used_current or j in used_previous:
                    continue
                used_current.add(i)
                used_previous.add(j)
                boxes[i] = CURRENT_WEIGHT * boxes[i] + (1 - CURRENT_WEIGHT) * prior_boxes[j]
                scores[i] = CURRENT_WEIGHT * scores[i] + (1 - CURRENT_WEIGHT) * prior_scores[j]
        self.key = (video, frame)
        self.previous = boxes, scores, labels
        return self.previous
