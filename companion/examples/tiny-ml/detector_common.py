"""Boxes, IoU and detection scores, with no neural network in sight."""
import numpy as np


def box_from_mask(mask):
    """(present, [x0, y0, x1, y1]) as fractions of the image. The maximum edge is exclusive:
    it lies one pixel beyond the last foreground pixel, so a full-width object gives 0 and 1."""
    a = np.asarray(mask) > 0
    if a.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    h, w = a.shape
    ys, xs = np.nonzero(a)
    if not len(xs):
        return 0.0, [0.0] * 4
    return 1.0, [float(xs.min() / w), float(ys.min() / h), float((xs.max() + 1) / w), float((ys.max() + 1) / h)]


def iou(a, b):
    """Area covered by both boxes, divided by area covered by either."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))

    def area(box):
        return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])

    union = area(a) + area(b) - ix * iy
    return ix * iy / union if union else 0.0


def detection_metrics(rows, threshold=0.5):
    """rows: dicts with present, probability, box, target_box. A found object needs both
    probability >= threshold and IoU >= 0.5; a confident box in the wrong place is a mistake."""
    tp = fp = fn = empty = false_alarms = 0
    overlaps = []
    for r in rows:
        present, fired = bool(r["present"]), r["probability"] >= threshold
        overlap = iou(r["box"], r["target_box"]) if present else 0.0
        if present:
            overlaps.append(overlap)
        found = present and fired and overlap >= 0.5
        tp += found
        fp += fired and not found
        fn += present and not found
        empty += not present
        false_alarms += fired and not present
    return {"mean_iou": sum(overlaps) / len(overlaps) if overlaps else None,
            "precision_at_iou_50": tp / (tp + fp) if tp + fp else 0.0,
            "recall_at_iou_50": tp / (tp + fn) if tp + fn else 0.0,
            "false_alarm_rate": false_alarms / empty if empty else None,
            "threshold": threshold, "images": len(rows), "empty_images": empty}
