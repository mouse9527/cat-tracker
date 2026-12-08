import json

import numpy as np
import pytest

from catgw import protocol as p
from catgw.yolo import postprocess


def test_parse_handshake_and_model_data():
    r = p.parse_request([json.dumps({"model_request": True, "model_name": "m.onnx"}).encode()])
    assert isinstance(r, p.ModelRequest) and r.model_name == "m.onnx"
    r = p.parse_request([json.dumps({"model_data": True, "model_name": "m.onnx"}).encode(), b"xx"])
    assert isinstance(r, p.ModelData) and r.size == 2
    assert json.loads(p.model_available_reply()) == {"model_available": True, "model_loaded": True}
    assert json.loads(p.model_saved_reply()) == {"model_saved": True, "model_loaded": True}


def test_parse_inference():
    t = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(1, 2, 3, 3)
    hdr = json.dumps({"shape": [1, 2, 3, 3], "dtype": "uint8", "model_type": "yologeneric"})
    r = p.parse_request([hdr.encode(), t.tobytes()])
    assert isinstance(r, p.InferRequest)
    assert np.array_equal(r.tensor, t)


@pytest.mark.parametrize("frames", [
    [],
    [b"not json"],
    [b"[1,2]"],
    [json.dumps({"shape": [1, 2], "dtype": "uint8"}).encode()],
    [json.dumps({"shape": [1, 2], "dtype": "uint8"}).encode(), b"abc"],
    [json.dumps({"dtype": "uint8"}).encode(), b"ab"],
])
def test_parse_rejects_malformed(frames):
    with pytest.raises(p.ProtocolError):
        p.parse_request(frames)


def test_to_model_input_layouts():
    img = np.random.default_rng(1).integers(0, 256, (4, 6, 3), dtype=np.uint8)
    want = img.tobytes()
    assert p.to_model_input(img[None], 6, 4) == want                       # NHWC uint8
    assert p.to_model_input(np.transpose(img, (2, 0, 1))[None], 6, 4) == want  # NCHW
    f = img.astype(np.float32) / 255.0                                     # input_dtype float
    assert p.to_model_input(f[None], 6, 4) == want
    assert p.to_model_input(img.astype(np.float32)[None], 6, 4) == want    # float_denorm
    with pytest.raises(p.ProtocolError):
        p.to_model_input(img[None], 8, 4)


def test_detection_roundtrip():
    d = np.zeros((20, 6), np.float32)
    d[0] = [15, 0.9, 0.1, 0.2, 0.3, 0.4]
    b = p.encode_detections(d)
    assert len(b) == p.REPLY_BYTES == 480
    assert np.array_equal(p.decode_detections(b), d)
    with pytest.raises(p.ProtocolError):
        p.decode_detections(b[:-4])


def test_numpy_postprocess_matches_cpp_semantics():
    n = 8400
    boxes = np.zeros((1, 4, n), np.float32)
    scores = np.zeros((1, 80, n), np.float32)
    boxes[0, :, 100] = [320, 320, 200, 160]
    scores[0, 15, 100] = 0.9
    boxes[0, :, 101] = [322, 320, 200, 160]   # duplicate -> NMS
    scores[0, 15, 101] = 0.8
    boxes[0, :, 200] = [100, 100, 50, 100]
    scores[0, 0, 200] = 0.6
    scores[0, 16, 300] = 0.2                  # below threshold
    out = postprocess([scores, boxes], 640, 640)
    assert out[0, 0] == 15 and abs(out[0, 1] - 0.9) < 1e-6
    np.testing.assert_allclose(out[0, 2:], [240 / 640, 220 / 640, 400 / 640, 420 / 640], atol=1e-6)
    assert out[1, 0] == 0
    assert not out[2:].any()
    combined = np.concatenate([boxes, scores], axis=1)  # original [1,84,8400]
    np.testing.assert_allclose(postprocess([combined], 640, 640), out)
    only_cats = postprocess([scores, boxes], 640, 640, classes=[15])
    assert only_cats[0, 0] == 15 and not only_cats[1:].any()
