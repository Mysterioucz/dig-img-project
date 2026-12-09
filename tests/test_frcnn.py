import random

import numpy as np

from dataset.frcnn import augment, resize_shape, xyxy_to_rows, yolo_to_xyxy


def test_resize_shape_matches_torchvision_rule():
    assert resize_shape(2000, 3000, 800, 1333) == (800, 1200)  # short side wins
    assert resize_shape(1000, 4000, 800, 1333) == (333, 1333)  # long side capped


def test_yolo_xyxy_round_trip():
    rows = np.array([[3, 0.5, 0.25, 0.1, 0.2], [0, 0.1, 0.9, 0.02, 0.04]])
    back = xyxy_to_rows(yolo_to_xyxy(rows, 300, 200), np.array([0.9, 0.5]), rows[:, 0], 300, 200)
    assert np.allclose(back[:, :5], rows, atol=1e-6)
    assert np.allclose(back[:, 5], [0.9, 0.5])


def test_augment_keeps_box_on_object():
    rng = random.Random(0)
    for _ in range(200):
        h, w = rng.randint(50, 120), rng.randint(50, 120)
        img = np.zeros((h, w, 3), np.uint8)
        x1, y1 = rng.randint(0, w - 20), rng.randint(0, h - 20)
        x2, y2 = x1 + rng.randint(5, 19), y1 + rng.randint(5, 19)
        img[y1:y2, x1:x2] = 255
        out, b = augment(img, np.array([[x1, y1, x2, y2]], np.float32), rng)
        ys, xs = np.where(out.max(2) > 128)
        assert np.allclose([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], b[0], atol=1)
