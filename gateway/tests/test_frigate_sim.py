"""frigate_sim --image: known frames for on-device acceptance (review R1 #5)."""
import numpy as np
import pytest
from frigate_sim import letterbox, load_image, make_tensor


def frame(h, w, seed=1):
    return np.random.default_rng(seed).integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_npy_exact_size_passes_through(tmp_path):
    img = frame(64, 48)
    p = tmp_path / "cat.npy"
    np.save(p, img)
    assert np.array_equal(load_image(str(p), 48, 64), img)
    np.save(p, img[None])                      # 1xHxWx3 dump from a tensor
    assert np.array_equal(load_image(str(p), 48, 64), img)


def test_raw_rgb(tmp_path):
    img = frame(32, 40)
    p = tmp_path / "cat.rgb"
    img.tofile(p)
    assert np.array_equal(load_image(str(p), 40, 32), img)
    with pytest.raises(ValueError):
        load_image(str(p), 40, 40)             # wrong size is an error, not a reshape


def test_letterbox_keeps_aspect_and_pads_grey():
    img = np.full((320, 640, 3), 200, np.uint8)
    out = letterbox(img, 640, 640)
    assert out.shape == (640, 640, 3)
    assert (out[:160] == 114).all() and (out[480:] == 114).all()
    assert (out[160:480] == 200).all()
    small = frame(2, 2)
    assert np.array_equal(letterbox(small, 4, 4), np.repeat(np.repeat(small, 2, 0), 2, 1))


@pytest.mark.parametrize("bad", [np.zeros((8, 8, 3), np.float32), np.zeros((8, 8), np.uint8),
                                 np.zeros((8, 8, 4), np.uint8)])
def test_non_rgb_uint8_rejected(tmp_path, bad):
    p = tmp_path / "bad.npy"
    np.save(p, bad)
    with pytest.raises(ValueError):
        load_image(str(p), 8, 8)


def test_tensor_from_image_in_frigate_layouts(tmp_path):
    img = frame(4, 4)
    p = tmp_path / "cat.npy"
    np.save(p, img)
    nhwc = make_tensor(4, 4, "uint8", "nhwc", image=str(p))
    assert nhwc.shape == (1, 4, 4, 3) and np.array_equal(nhwc[0], img)
    nchw = make_tensor(4, 4, "float32", "nchw", image=str(p))
    assert nchw.shape == (1, 3, 4, 4)
    assert np.allclose(nchw[0], img.transpose(2, 0, 1) / 255.0)


def test_png_via_pillow(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    img = frame(30, 20)
    p = tmp_path / "cat.png"
    Image.fromarray(img).save(p)
    assert np.array_equal(load_image(str(p), 20, 30), img)
