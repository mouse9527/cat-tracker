"""Frigate `zmq` detector protocol (server side).

Checked against frigate/detectors/plugins/zmq_ipc.py at v0.18.4 and dev
(2026-12-08); 0.17.0 is the same minus the optional input-transform offload.

Client (Frigate) uses a REQ socket:
  * handshake  [ {"model_request": true, "model_name": str} ]
      -> reply   [ {"model_available": bool, "model_loaded": bool, ...} ]
      if not available Frigate sends
               [ {"model_data": true, "model_name": str}, <model bytes> ]
      -> reply   [ {"model_saved": bool, "model_loaded": bool} ]
  * inference  [ {"shape": [...], "dtype": "uint8", "model_type": "...",
                  (dev only, when offload is on) "input_tensor", "input_dtype"},
                 <raw C-order tensor bytes> ]
      -> reply   480 bytes = float32 [20, 6]   (or [header, tensor])
    rows are [class_id, score, y_min, x_min, y_max, x_max], normalised to
    0..1, sorted by score descending, zero padded (Frigate stops reading at the
    first row below its threshold).
  * any timeout (request_timeout_ms, default 200) or malformed reply counts as
    zero detections and Frigate recreates its socket and re-handshakes.

We never advertise input_transform_offload, so Frigate applies its own model
config transform (recommended: input_tensor nhwc, input_dtype int ->
uint8 [1, H, W, 3]).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

DETECTION_ROWS = 20
DETECTION_COLS = 6
REPLY_BYTES = DETECTION_ROWS * DETECTION_COLS * 4
EMPTY_DETECTIONS = np.zeros((DETECTION_ROWS, DETECTION_COLS), np.float32)


class ProtocolError(ValueError):
    pass


@dataclass
class ModelRequest:
    model_name: str


@dataclass
class ModelData:
    model_name: str
    size: int


@dataclass
class InferRequest:
    tensor: np.ndarray
    header: dict[str, Any]


def parse_request(frames: list[bytes]) -> ModelRequest | ModelData | InferRequest:
    if not frames:
        raise ProtocolError("empty request")
    try:
        header = json.loads(bytes(frames[0]).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"bad header: {exc}") from exc
    if not isinstance(header, dict):
        raise ProtocolError("header is not an object")
    if header.get("model_request"):
        return ModelRequest(str(header.get("model_name", "")))
    if header.get("model_data"):
        size = len(frames[1]) if len(frames) > 1 else 0
        return ModelData(str(header.get("model_name", "")), size)
    if len(frames) < 2:
        raise ProtocolError("inference request without tensor frame")
    try:
        shape = tuple(int(x) for x in header["shape"])
        dtype = np.dtype(header.get("dtype", "uint8"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ProtocolError(f"bad tensor header: {exc}") from exc
    buf = frames[1]
    expected = int(np.prod(shape)) * dtype.itemsize
    if len(buf) != expected:
        raise ProtocolError(f"tensor is {len(buf)} bytes, header says {expected}")
    return InferRequest(np.frombuffer(buf, dtype=dtype).reshape(shape), header)


def to_model_input(t: np.ndarray, width: int, height: int) -> bytes:
    """Normalise Frigate's tensor to contiguous uint8 NHWC [H, W, 3] bytes."""
    a = t
    while a.ndim > 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 3:
        raise ProtocolError(f"expected an image tensor, got shape {t.shape}")
    if a.shape[0] == 3 and a.shape[2] != 3:  # CHW -> HWC
        a = np.transpose(a, (1, 2, 0))
    if a.shape != (height, width, 3):
        raise ProtocolError(
            f"tensor shape {tuple(t.shape)} does not match model {height}x{width}x3; "
            "set Frigate model width/height to the exported size"
        )
    if a.dtype != np.uint8:
        f = a.astype(np.float32)
        if f.size and float(f.max()) <= 1.0 + 1e-6:  # Frigate input_dtype: float
            f = f * 255.0
        a = np.clip(np.rint(f), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a).tobytes()


def encode_detections(det: np.ndarray) -> bytes:
    d = np.ascontiguousarray(det, dtype=np.float32)
    if d.shape != (DETECTION_ROWS, DETECTION_COLS):
        raise ValueError(f"detections must be 20x6, got {d.shape}")
    return d.tobytes()


def decode_detections(buf: bytes) -> np.ndarray:
    if len(buf) != REPLY_BYTES:
        raise ProtocolError(f"detections must be {REPLY_BYTES} bytes, got {len(buf)}")
    return np.frombuffer(buf, dtype=np.float32).reshape(DETECTION_ROWS, DETECTION_COLS)


def model_available_reply() -> bytes:
    # The model lives on the backends; whatever file Frigate names, say it is
    # loaded so Frigate never uploads it.
    return json.dumps({"model_available": True, "model_loaded": True}).encode()


def model_saved_reply() -> bytes:
    return json.dumps({"model_saved": True, "model_loaded": True}).encode()
