import numpy as np

from dataset.evaluate import evaluate_dirs, iou
from dataset.prepare import assign_boards

GT = "0 0.5 0.5 0.1 0.1\n3 0.2 0.2 0.05 0.05\n"


def run(tmp_path, preds):
    (tmp_path / "gt").mkdir()
    (tmp_path / "pred").mkdir()
    (tmp_path / "gt" / "a.txt").write_text(GT)
    (tmp_path / "pred" / "a.txt").write_text(preds)
    return evaluate_dirs(tmp_path / "pred", tmp_path / "gt")


def test_perfect(tmp_path):
    o = run(tmp_path, "0 0.5 0.5 0.1 0.1 0.9\n3 0.2 0.2 0.05 0.05 0.8\n")["overall"]
    assert o["map50"] > 0.99 and o["recall"] > 0.99 and o["precision"] > 0.99


def test_one_missed_and_wrong_class(tmp_path):
    # class-3 box predicted as class 0 -> FP for class 0, FN for class 3
    m = run(tmp_path, "0 0.5 0.5 0.1 0.1 0.9\n0 0.2 0.2 0.05 0.05 0.8\n")
    assert m["per_class"]["short"]["recall"] == 0
    assert m["per_class"]["missing_hole"]["recall"] > 0.99


def test_iou():
    a = np.array([[0.5, 0.5, 0.2, 0.2]])
    assert np.isclose(iou(a, a)[0, 0], 1)
    assert np.isclose(iou(a, np.array([[0.6, 0.5, 0.2, 0.2]]))[0, 0], 1 / 3)


def test_board_split_disjoint_and_sized():
    counts = {"01": 120, "04": 120, "10": 32, **{b: 60 for b in ["05", "06", "07", "08", "09", "11", "12"]}}
    s = assign_boards(counts)
    allb = s["train"] + s["val"] + s["test"]
    assert sorted(allb) == sorted(counts) and len(set(allb)) == len(allb)
    total = sum(counts.values())
    for k in ("val", "test"):
        assert sum(counts[b] for b in s[k]) >= 0.15 * total


def test_map75_and_confusion(tmp_path):
    # class-0 box shifted: IoU = 0.6 -> counts at 0.5, not at 0.75; class-3 box predicted as class 0
    m = run(tmp_path, "0 0.525 0.5 0.1 0.1 0.9\n0 0.2 0.2 0.05 0.05 0.8\n")
    mh = m["per_class"]["missing_hole"]
    assert mh["map50"] > 0.99 and mh["map75"] == 0
    cm = np.array(m["confusion_matrix"]["rows_pred_cols_true"])  # rows = pred, cols = true
    assert cm[0, 0] == 1 and cm[0, 3] == 1 and cm.sum() == 2


def test_align_recovers_rotation():
    import cv2

    from dataset.preprocess import align

    rng = np.random.default_rng(0)
    tpl = cv2.GaussianBlur((rng.random((400, 600, 3)) * 255).astype(np.uint8), (5, 5), 0)
    M = cv2.getRotationMatrix2D((300, 200), 7, 1.0)
    moved = cv2.warpAffine(tpl, M, (600, 400))
    out, _, inliers = align(moved, tpl, scale=1.0)
    centre = (slice(100, 300), slice(150, 450))
    assert inliers > 50
    assert np.abs(out[centre].astype(int) - tpl[centre]).mean() < 10


def test_median_beats_salt_pepper():
    from dataset.preprocess import add_salt_pepper, median, psnr

    clean = np.full((100, 100, 3), 120, np.uint8)
    noisy = add_salt_pepper(clean, 0.05)
    assert psnr(clean, median(noisy)) > psnr(clean, noisy) + 10
