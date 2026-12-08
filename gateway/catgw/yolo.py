"""YOLOv8 post-processing in numpy, for the CPU fallback.

Mirrors phone-npu/src/postprocess.cpp (and Frigate's yolo-generic
post_process_yolo): best class per anchor, score threshold, class-agnostic
NMS, top 20 rows [class, score, y1, x1, y2, x2] normalised to 0..1.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .protocol import DETECTION_COLS, DETECTION_ROWS


def _channels_first(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    while a.ndim > 2 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 2:
        raise ValueError(f"unexpected output shape {a.shape}")
    return a if a.shape[0] < a.shape[1] else a.T


def postprocess(
    outputs: Sequence[np.ndarray],
    width: int,
    height: int,
    score_threshold: float = 0.4,
    iou_threshold: float = 0.4,
    classes: Sequence[int] | None = None,
) -> np.ndarray:
    if len(outputs) == 1:
        p = _channels_first(outputs[0])
        boxes, scores = p[:4], p[4:]
    elif len(outputs) == 2:
        a, b = (_channels_first(o) for o in outputs)
        boxes, scores = (a, b) if a.shape[0] == 4 else (b, a)
        if boxes.shape[0] != 4:
            raise ValueError("cannot find the 4-channel boxes output")
    else:
        raise ValueError(f"expected 1 or 2 outputs, got {len(outputs)}")

    if classes:
        mask = np.full(scores.shape[0], -np.inf, np.float32)
        mask[[c for c in classes if 0 <= c < scores.shape[0]]] = 0
        scores = scores + mask[:, None]
    cls = np.argmax(scores, axis=0)
    best = scores[cls, np.arange(scores.shape[1])]
    keep = best >= score_threshold
    cls, best, boxes = cls[keep], best[keep], boxes[:, keep]

    x, y, w, h = boxes
    x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
    order = np.argsort(-best, kind="stable")[:300]
    kept: list[int] = []
    areas = (x2 - x1) * (y2 - y1)
    for i in order:
        if kept:
            k = np.array(kept)
            ix1 = np.maximum(x1[i], x1[k])
            iy1 = np.maximum(y1[i], y1[k])
            ix2 = np.minimum(x2[i], x2[k])
            iy2 = np.minimum(y2[i], y2[k])
            inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
            union = areas[i] + areas[k] - inter
            iou = np.where(union > 0, inter / np.where(union > 0, union, 1), 0)
            if np.any(iou > iou_threshold):
                continue
        kept.append(int(i))
        if len(kept) == DETECTION_ROWS:
            break

    out = np.zeros((DETECTION_ROWS, DETECTION_COLS), np.float32)
    for r, i in enumerate(kept):
        out[r] = [
            cls[i],
            best[i],
            np.clip(y1[i] / height, 0, 1),
            np.clip(x1[i] / width, 0, 1),
            np.clip(y2[i] / height, 0, 1),
            np.clip(x2[i] / width, 0, 1),
        ]
    return out
