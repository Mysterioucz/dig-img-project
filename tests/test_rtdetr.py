"""Fast RT-DETR module tests (no model download or training)."""
from __future__ import annotations

from unittest import mock

import numpy as np

from dataset.evaluate import read_boxes
from dataset.rtdetr import build_parser, default_batch, format_pred_lines


def test_parser_defaults():
    a = build_parser().parse_args([])
    assert a.exp == "E2_rtdetr"
    assert a.imgsz == 640
    assert a.model == "rtdetr-l.pt"
    assert not a.train


def test_parser_train_overrides():
    a = build_parser().parse_args(
        ["--train", "--exp", "E2_rtdetr_1024", "--imgsz", "1024", "--epochs", "30",
         "--patience", "0", "--batch", "8", "--lr0", "0.001", "--model", "rtdetr-x.pt", "--device", "cpu"])
    assert a.train and a.exp == "E2_rtdetr_1024" and a.imgsz == 1024
    assert a.epochs == 30 and a.patience == 0 and a.batch == 8
    assert a.lr0 == 0.001 and a.model == "rtdetr-x.pt" and a.device == "cpu"


def test_default_device_cuda():
    import torch

    with mock.patch.object(torch.cuda, "is_available", return_value=True):
        from dataset.rtdetr import default_device

        assert default_device() == "cuda:0"


def test_default_device_mps():
    import torch

    with mock.patch.object(torch.cuda, "is_available", return_value=False), \
         mock.patch.object(torch.backends.mps, "is_available", return_value=True):
        from dataset.rtdetr import default_device

        assert default_device() == "mps"


def test_default_batch():
    assert default_batch("0") == -1
    assert default_batch("cuda:0") == -1
    assert default_batch("mps") == 4
    assert default_batch("cpu") == 4


def test_format_pred_lines_read_boxes_roundtrip(tmp_path):
    cls_map = {0: 2, 1: 0}
    text = format_pred_lines(
        [(0.5, 0.5, 0.1, 0.1), (0.2, 0.3, 0.05, 0.04)],
        [0, 1],
        [0.8765, 0.4321],
        cls_map,
    )
    assert text == "2 0.500000 0.500000 0.100000 0.100000 0.8765\n0 0.200000 0.300000 0.050000 0.040000 0.4321\n"
    path = tmp_path / "pred.txt"
    path.write_text(text)
    rows = read_boxes(path)
    assert rows.shape == (2, 6)
    assert rows[0, 0] == 2 and np.isclose(rows[0, 5], 0.8765)
    assert rows[1, 0] == 0 and np.isclose(rows[1, 3], 0.05)


def test_format_pred_lines_skips_unknown_classes():
    assert format_pred_lines([(0.5, 0.5, 0.1, 0.1)], [99], [0.9], {0: 1}) == ""