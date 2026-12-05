# PCB-QC Output Contract v1.1

ข้อตกลงกลางของทีม: **ทุก module (`copper_trace`, `component_presence`, `resistor_value`) และทุก method (classical, YOLOv8, ResNet, SAM) ต้องส่งผลในรูปแบบเดียวกัน** เพื่อให้ใช้ evaluator ตัวเดียว ได้ตัวเลขที่เทียบกันได้ และต่อกันเป็น end-to-end demo ได้โดยไม่ต้องแก้โค้ดใคร

> ถ้าอยากเปลี่ยนอะไรในไฟล์นี้ ให้บอก Integration ก่อน ห้ามแก้เอง เพราะถ้าชื่อ label หรือ format เปลี่ยน ผลที่ทุกคนรันไว้แล้วจะใช้ไม่ได้ทั้งหมด

v1.1: เปลี่ยนชื่อ track A/B/C เป็นชื่อ module และย้ายโค้ดเข้าโครงสร้าง `data/` · `src/` · `results/`

---

## 1. ชื่อ module

| Module | ตรวจอะไร |
|---|---|
| `copper_trace` | defect บนเส้นทองแดงของแผงเปล่า (short, open, spur ฯลฯ) |
| `component_presence` | component ที่หายจากแผงที่ประกอบแล้ว |
| `resistor_value` | ค่าของ resistor จากแถบสี เทียบกับ BOM |

ชื่อเหล่านี้ใช้เหมือนกันทุกที่: ชื่อโฟลเดอร์, ชื่อไฟล์ และค่า `track` ใน JSONL

## 2. สิ่งที่แต่ละ module ต้องส่ง

| # | ไฟล์ | ส่งเมื่อ |
|---|---|---|
| 1 | `data/gt/<module>.jsonl` (ground truth ของ dataset ตัวเอง แปลงเป็น format นี้) | สัปดาห์ 1 |
| 2 | ยืนยันรายชื่อ label ใน `src/pcbqc/schema.py → LABELS` (`component_presence` ต้องเพิ่ม component class) | สัปดาห์ 1 |
| 3 | `data/golden/<module>/` ภาพ golden / template (ถ้า module ใช้) | สัปดาห์ 1 |
| 4 | `results/<module>/<method>/predictions.jsonl` baseline + 3 experiments | สัปดาห์ 3 |
| 5 | `src/<module>/inspector_<method>.py` (class `Inspector` สำหรับ demo) อย่างน้อย 1 classical + 1 DL | สัปดาห์ 3 |
| 6 | `results/<module>/<method>/failures.csv` ที่กรอกคอลัมน์ `cause` แล้ว | สัปดาห์ 4 |
| — | `data/splits/<module>.json`, evaluator, `compare.py`, test card, demo | Integration, สัปดาห์ 1 |

## 3. โครงสร้าง repo

```
data/
  raw/<module>/                 dataset ที่ดาวน์โหลดมา (ไม่ commit)
  gt/<module>.jsonl             ground truth
  golden/<module>/              ภาพ golden / template
  splits/<module>.json          train / val / test (สร้างครั้งเดียว ห้ามสร้างใหม่)
  testcard/                     ภาพ test card + bom.json
src/
  pcbqc/                        โค้ดกลาง (Integration ดูแล) ห้ามแก้
  inspector_template.py         copy ไปเป็น src/<module>/inspector_<method>.py
  copper_trace/  component_presence/  resistor_value/
  integration/                  make_test_card.py, consistency.py, demo.py
results/
  <module>/<method>/            predictions.jsonl, metrics.json, failures.csv
  testcard/<module>/<method>/   ผลบน test card
weights/<module>/               ไม่ commit, แชร์ผ่าน drive
```

ติดตั้งครั้งเดียวที่ root ของ repo: `uv sync` แล้วทุกโฟลเดอร์ใน `src/` จะ import ได้ (`import pcbqc`, `from copper_trace.inspector_classical import Inspector`) รันเครื่องมือด้วย `uv run python -m pcbqc.<tool>` ถ้า module ต้องใช้ library เพิ่ม (เช่น `ultralytics`) ให้ `uv add <package>` แล้ว commit ทั้ง `pyproject.toml` และ `uv.lock`

`method` ใช้ชื่อตัวเล็กไม่มีช่องว่าง เช่น `classical`, `yolov8`, `resnet`, `sam` ถ้าลองหลายแบบให้ต่อท้าย เช่น `classical_otsu`, `classical_kmeans`

## 4. Format: 1 บรรทัด = 1 รูป (JSONL)

```json
{"version": "1.0",
 "image_id": "01_short_07",
 "track": "copper_trace",
 "method": "classical",
 "image_size": [600, 800],
 "verdict": "FAIL",
 "runtime_ms": 42.1,
 "detections": [
   {"bbox": [120.0, 88.5, 160.0, 130.0], "label": "short", "score": 0.83}
 ]}
```

| field | ความหมาย | กฎ |
|---|---|---|
| `image_id` | ชื่อไฟล์รูปโดยไม่มีนามสกุล | ต้องตรงกับใน `data/splits/<module>.json` |
| `track` | ชื่อ module | หนึ่งใน 3 ชื่อในข้อ 1 |
| `image_size` | `[H, W]` ของ**รูปต้นฉบับ** | ไม่ใช่ขนาดหลัง resize |
| `verdict` | ผลระดับรูป `PASS` / `FAIL` | `FAIL` = บอร์ดนี้ต้องส่งคืน |
| `runtime_ms` | เวลาประมวลผลต่อรูป (ไม่รวมอ่านไฟล์) | ถ้าใช้ `run_one()` จะจับเวลาให้เอง |
| `bbox` | `[x1, y1, x2, y2]` หน่วย pixel | **พิกัดของรูปต้นฉบับ** (ดูข้อ 6) |
| `label` | ชื่อ class | ต้องอยู่ใน `LABELS[track]` ตัวเล็กทั้งหมด |
| `score` | ความมั่นใจ 0–1 | ดูข้อ 7 สำหรับ classical |
| `attrs` | ข้อมูลเพิ่มเติม (ไม่บังคับ) | `resistor_value` ใช้ (ดูข้อ 5) |
| `polygon` | outline ของ mask (ไม่บังคับ) | `[[x, y], ...]` สำหรับ SAM |

รูปที่**ไม่มี defect ก็ต้องมีบรรทัดของมัน** โดยใส่ `"detections": []` และ `"verdict": "PASS"` ถ้าไม่มีบรรทัด evaluator จะนับว่าไม่ได้ทำนาย และตัว defect ในรูปนั้นจะถูกนับเป็น FN ทั้งหมด

Ground truth ใช้ format เดียวกันทุกอย่าง แค่ตั้ง `"method": "gt"` และ `"score": 1.0`

## 5. Label ของแต่ละ module

| Module | `label` ที่ใช้ได้ | label ที่ทำให้ `FAIL` |
|---|---|---|
| `copper_trace` | `missing_hole`, `mouse_bite`, `open_circuit`, `short`, `spur`, `spurious_copper` | ทุกตัว |
| `component_presence` | `missing_component`, `broken_lead` + **component class ที่เจ้าของ module ต้องเพิ่ม** | เฉพาะ `missing_component`, `broken_lead` |
| `resistor_value` | `resistor` | ค่าใน `attrs` ไม่ตรง (ดูด้านล่าง) |

**`resistor_value`** ใส่ผลการอ่านแถบสีไว้ใน `attrs`:

```json
{"bbox": [...], "label": "resistor", "score": 0.9,
 "attrs": {"bands": ["brown", "black", "red", "gold"],
           "value_ohm": 1000.0,
           "expected_ohm": 1000.0}}
```
- `bands` เรียงจากแถบแรก (ฝั่งตรงข้ามแถบ tolerance) ชื่อสีต้องอยู่ใน `BAND_COLORS`: black, brown, red, orange, yellow, green, blue, violet, grey, white, gold, silver
- `expected_ohm` มาจาก BOM ใช้เฉพาะ test card และ demo; ใน GT ของ dataset ไม่ต้องใส่
- evaluator วัด `bands` accuracy และ `value_ohm` accuracy ของ resistor ที่ detect ถูก

## 6. กับดักเรื่องพิกัด (พลาดกันบ่อยที่สุด)

- **YOLO** resize/letterbox รูปก่อนเข้าโมเดล ถ้าใช้ `ultralytics` ให้เรียก `pcbqc.convert.from_ultralytics(result, class_names)` ซึ่งจะได้พิกัดรูปต้นฉบับอยู่แล้ว ถ้าเขียน loop เอง ต้องแปลงกลับเอง
- **Tiling** (ภาพใหญ่อย่าง Kuo) ทำภายใน `predict()` แล้วบวก offset ของ tile กลับก่อนคืนผล
- **ORB registration** ถ้าหา defect บนรูปที่ warp เข้าหา template แล้ว box ที่ได้จะอยู่ในพิกัดของ template ต้องแปลงกลับด้วย `pcbqc.convert.unwarp_bbox(bbox, H)` โดย `H` คือ homography ที่ใช้ warp รูปทดสอบ → template
- **YOLO label file** ใช้ `cx cy w h` แบบ normalize แต่ contract ใช้ `x1 y1 x2 y2` แบบ pixel ให้ใช้ `from_yolo_txt()` แปลง
- `cv2.imread` ได้ **BGR** ถ้าโมเดลต้องการ RGB ให้แปลงภายใน `predict()` เอง ห้ามเปลี่ยน input ของ interface

`validate.py` จะจับ box ที่ `x2 < x1` (เขียนเป็น xywh โดยไม่ตั้งใจ) และ box ที่เกินขอบรูป (ลืมแปลงพิกัดกลับ) ให้

## 7. Score ของวิธี classical

mAP คำนวณจากการเรียงผลตาม `score` ถ้าทุก box ได้ `1.0` เท่ากันหมด กราฟ precision-recall จะเหลือจุดเดียว ทำให้ mAP ของ classical ต่ำกว่าความจริงและเทียบกับ DL ไม่ได้ ให้ใส่ค่าที่สะท้อนความมั่นใจ เช่น
- ค่าเฉลี่ยของ |diff| ใน blob ÷ 255 (`copper_trace`, `component_presence`)
- 1 − NCC จาก template matching (`component_presence`)
- 1 − ระยะห่างสีเฉลี่ยของแถบ (`resistor_value`)

`pcbqc.convert.mask_to_detections(mask, label, score_fn=...)` แปลง binary mask หลังทำ morphology เป็น detection ให้ทีละ connected component

## 8. Interface สำหรับ demo

copy `src/inspector_template.py` ไปเป็น `src/<module>/inspector_<method>.py` แล้วแก้แค่ `track`, `method` และเนื้อหาใน `predict()`

```python
class Inspector:
    track = "copper_trace"
    method = "classical"
    def __init__(self, golden_dir=None): ...   # load weights / template ครั้งเดียว
    def predict(self, image_bgr, image_id) -> ImageResult: ...
```
- input: รูปจาก `cv2.imread` ขนาดเดิม (uint8, H×W×3, BGR)
- output: `ImageResult` 1 ตัว
- ภาพ golden: ใช้ `self.golden_for(image_id)` ซึ่งหา `<golden_dir>/<image_id>.png` ก่อน แล้วค่อยหา `<golden_dir>/<board_id>.png` ตอนรัน test card Integration จะส่ง `golden_dir` ของ test card เข้ามาแทน
- Integration เรียกทุก module บนรูปเดียวกัน บอร์ด `FAIL` ถ้า module ใดก็ตามบอก `FAIL`

## 9. ขั้นตอนก่อนส่งผล

```bash
# 1) รันโมเดลบน test split
uv run python -m copper_trace.inspector_classical --images data/raw/copper_trace/images \
    --split data/splits/copper_trace.json --golden-dir data/golden/copper_trace \
    --out results/copper_trace/classical/predictions.jsonl
# 2) ตรวจ format ต้องได้ OK
uv run python -m pcbqc.validate results/copper_trace/classical/predictions.jsonl \
    --gt data/gt/copper_trace.jsonl --split data/splits/copper_trace.json
# 3) คำนวณ metric
uv run python -m pcbqc.evaluate --gt data/gt/copper_trace.jsonl \
    --pred results/copper_trace/classical/predictions.jsonl --split data/splits/copper_trace.json
```

- ใช้ **test split** ที่ Integration สร้างเท่านั้นในการรายงานผล ห้าม tune threshold บน test (ใช้ val)
- ค่า default: IoU 0.5 สำหรับนับ TP, score threshold 0.25 สำหรับ P/R/F1 (AP ใช้ทุก box)

## 10. Metric ที่ได้ (`metrics.json`)

| กลุ่ม | ค่า | ใช้ตอบคำถาม |
|---|---|---|
| detection | `map50`, precision, recall, F1 (รวมและแยก class) | หา defect เจอตรงตำแหน่งไหม |
| verdict | `defect_recall`, `escape_rate`, `false_alarm_rate` | บอร์ดเสียหลุดไปถึงลูกค้ากี่ % / บอร์ดดีถูกตีกลับกี่ % |
| attributes (`resistor_value`) | `bands`, `value_ohm` accuracy | อ่านค่า resistor ถูกไหม |
| runtime | mean, p95 (ms/รูป) | เร็วพอจะแทนคน QC ไหม |

`escape_rate` สำคัญที่สุดในเชิงธุรกิจ เพราะบอร์ดเสียที่หลุดไปคือต้นทุนส่งคืนที่โปรเจกต์ต้องการลด

## 11. Failure case analysis

`evaluate.py` สร้าง `failures.csv` ที่มีทุกเคส FP / FN / ATTR_MISMATCH / VERDICT_* ให้เจ้าของ module กรอกคอลัมน์ `cause` ด้วยค่าใดค่าหนึ่งต่อไปนี้ เพื่อให้นำมารวมเป็นกราฟเดียวกันได้:

`lighting` · `glare` · `small_object` · `occlusion` · `registration_fail` · `similar_color` · `annotation_error` · `other`

คอลัมน์ `note` เขียนอิสระ ถ้ามีเคสน่าสนใจให้ใส่รูปประกอบไว้ใน `results/<module>/<method>/failure_images/`
