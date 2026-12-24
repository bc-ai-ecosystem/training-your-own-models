"""Two scores for a predicted mask: how much area agrees, and how much of the outline agrees.

Boundary F1 here counts outline pixels that lie within a square neighbourhood of the other
outline. It is not the "Boundary IoU" of Cheng et al. Run this file for the one-pixel example.
"""
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

SQUARE = np.ones((3, 3), bool)


def outline_pixels(mask):
    return mask ^ binary_erosion(mask, SQUARE, border_value=0)


def mask_scores(pred, target, tolerance=2):
    """Two empty masks agree perfectly (1). One empty and one not: nothing agrees (0)."""
    p, t = np.asarray(pred, bool), np.asarray(target, bool)
    if p.shape != t.shape:
        raise ValueError("mask shapes differ")
    if tolerance < 0:
        raise ValueError("tolerance cannot be negative")
    union = (p | t).sum()
    iou = float((p & t).sum() / union) if union else 1.0
    pb, tb = outline_pixels(p), outline_pixels(t)
    if not pb.any() or not tb.any():
        return {"iou": iou, "boundary_f1": float(pb.any() == tb.any())}

    def widen(edge):
        return binary_dilation(edge, SQUARE, iterations=tolerance) if tolerance else edge

    precision = (pb & widen(tb)).sum() / pb.sum()
    recall = (tb & widen(pb)).sum() / tb.sum()
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"iou": iou, "boundary_f1": float(f1)}


if __name__ == "__main__":
    square = np.zeros((128, 128), bool)
    square[16:112, 16:112] = True
    moved = np.roll(square, 1, axis=1)
    print("a 96 x 96 square, moved one pixel to the right")
    print(f"  IoU                          {mask_scores(moved, square)['iou']:.3f}")
    for tolerance in (0, 1):
        print(f"  boundary F1, tolerance {tolerance} px  {mask_scores(moved, square, tolerance)['boundary_f1']:.3f}")
