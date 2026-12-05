import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from pcbqc import Detection, ImageResult, read_jsonl, validate_result, write_jsonl  # noqa: E402
from pcbqc.convert import from_yolo_txt, unwarp_bbox  # noqa: E402
from pcbqc.evaluate import evaluate  # noqa: E402
from pcbqc.pipeline import run_pipeline  # noqa: E402


def R(iid, verdict, dets, track="copper_trace", method="gt", size=(300, 300)):
    return ImageResult(iid, track, method, list(size), verdict, dets)


GT_A = {
    "img1": R("img1", "FAIL", [Detection([10, 10, 50, 50], "short"),
                               Detection([100, 100, 140, 140], "spur")]),
    "img2": R("img2", "PASS", []),
    "img3": R("img3", "FAIL", [Detection([5, 5, 25, 25], "open_circuit")]),
}
PRED_A = {
    "img1": R("img1", "FAIL", [Detection([12, 12, 50, 50], "short", 0.9),
                               Detection([200, 200, 220, 220], "short", 0.3)], method="m"),
    "img2": R("img2", "PASS", [Detection([0, 0, 10, 10], "spur", 0.2)], method="m"),
    "img3": R("img3", "PASS", [], method="m"),
}


def test_detection_and_verdict_metrics():
    m, failures, missing = evaluate(GT_A, PRED_A, iou_thr=0.5, score_thr=0.25)
    d, v = m["detection"], m["verdict"]
    assert missing == []
    assert math.isclose(d["micro_precision"], 0.5)          # 1 TP, 1 FP
    assert math.isclose(d["micro_recall"], 1 / 3)           # 1 TP, 2 FN
    pc = d["per_class"]
    assert pc["short"]["ap50"] == 1.0                       # TP ranked above FP
    assert pc["spur"]["ap50"] == 0.0 and pc["open_circuit"]["ap50"] == 0.0
    assert pc["mouse_bite"]["ap50"] is None                 # no GT -> excluded from mAP
    assert math.isclose(d["map50"], 1 / 3)
    assert (v["TP"], v["TN"], v["FN"], v["FP"]) == (1, 1, 1, 0)
    assert math.isclose(v["defect_recall"], 0.5) and v["false_alarm_rate"] == 0.0
    types = sorted(f["type"] for f in failures)
    assert types == ["FN", "FN", "FP", "VERDICT_FN"]


def test_missing_prediction_counts_as_empty():
    pred = {k: v for k, v in PRED_A.items() if k != "img1"}
    m, _, missing = evaluate(GT_A, pred)
    assert missing == ["img1"] and m["detection"]["per_class"]["short"]["fn"] == 1


def test_track_c_attributes():
    gt = {"r1": R("r1", "PASS", [Detection([0, 0, 40, 10], "resistor", attrs={
        "bands": ["brown", "black", "red", "gold"], "value_ohm": 1000})], track="resistor_value")}
    pred = {"r1": R("r1", "PASS", [Detection([1, 0, 40, 10], "resistor", 0.8, attrs={
        "bands": ["brown", "black", "orange", "gold"], "value_ohm": 1000.0})],
        track="resistor_value", method="classical")}
    m, failures, _ = evaluate(gt, pred)
    assert m["attributes"]["bands"]["accuracy"] == 0.0
    assert m["attributes"]["value_ohm"]["accuracy"] == 1.0
    assert [f["type"] for f in failures] == ["ATTR_MISMATCH"]


def test_validator_catches_common_mistakes():
    bad = R("x", "PASS", [Detection([10, 10, 5, 5], "short", 0.9),            # xywh by mistake
                          Detection([0, 0, 900, 50], "short", 0.9),           # resized coords
                          Detection([0, 0, 5, 5], "Short", 1.7)], method="m")  # label case, score
    errs = validate_result(bad)
    joined = " | ".join(errs)
    assert "x2>x1" in joined and "outside image" in joined
    assert "not in LABELS" in joined and "not in [0, 1]" in joined
    assert any(e.endswith("(warning)") for e in errs)  # PASS with defects


def test_yolo_and_unwarp():
    p = ROOT / "tests" / "_tmp.txt"
    p.write_text("3 0.5 0.5 0.2 0.1 0.77\n")
    d = from_yolo_txt(p, (100, 200), ["missing_hole", "mouse_bite", "open_circuit", "short"])[0]
    p.unlink()
    assert d.label == "short" and np.allclose(d.bbox, [80, 45, 120, 55]) and d.score == 0.77
    H = np.array([[1, 0, 30], [0, 1, -10], [0, 0, 1]], float)  # image -> template shift
    assert np.allclose(unwarp_bbox([40, 20, 60, 40], H), [10, 30, 30, 50])


def test_jsonl_roundtrip_and_pipeline(tmp_path):
    f = tmp_path / "p.jsonl"
    write_jsonl(f, PRED_A.values())
    back = {r.image_id: r for r in read_jsonl(f)}
    assert back["img1"].detections[0].bbox == [12, 12, 50, 50]

    class Fake:
        def __init__(self, track, verdict):
            self.track, self.method, self.v = track, "fake", verdict

        def predict(self, img, iid):
            return ImageResult(iid, self.track, self.method, list(img.shape[:2]), self.v, [])

    img = np.zeros((300, 300, 3), np.uint8)
    out = run_pipeline([Fake("copper_trace", "PASS"), Fake("component_presence", "FAIL"), Fake("resistor_value", "PASS")], img, "b1")
    assert out["verdict"] == "FAIL" and out["failed_by"] == ["component_presence"]


def test_cli_end_to_end(tmp_path):
    gt, pr = tmp_path / "gt.jsonl", tmp_path / "res" / "copper_trace" / "classical" / "predictions.jsonl"
    write_jsonl(gt, GT_A.values())
    write_jsonl(pr, [ImageResult(r.image_id, "copper_trace", "classical", r.image_size, r.verdict,
                                 r.detections) for r in PRED_A.values()])
    split = tmp_path / "split.json"
    run = lambda *a: subprocess.run([sys.executable, "-m", *a], cwd=ROOT,
                                    capture_output=True, text=True)
    r = run("pcbqc.make_split", str(gt), str(split), "--ratios", "0", "0", "1")
    assert r.returncode == 0, r.stderr
    r = run("pcbqc.validate", str(pr), "--gt", str(gt), "--split", str(split))
    assert r.returncode == 0, r.stdout
    r = run("pcbqc.evaluate", "--gt", str(gt), "--pred", str(pr), "--split", str(split))
    assert r.returncode == 0, r.stderr
    assert json.loads((pr.parent / "metrics.json").read_text())["n_images"] == 3
    r = run("pcbqc.compare", str(tmp_path / "res"))
    assert "| copper_trace | classical | 3 | 0.333 |" in r.stdout, r.stdout
