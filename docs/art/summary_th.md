# สรุปงาน Art — E2: RT-DETR (สำหรับอธิบายเพื่อนในทีม)

> ใช้ dataset & board-disjoint split ชุดเดียวกับฉัตร 100% (`train`: 420 รูป / 5 บอร์ด, `val`: 120 รูป / 2 บอร์ด, `test`: 153 รูป / 3 บอร์ด `05, 06, 10`)

## 1. สิ่งที่เราทำคืออะไร?
- ฉัตรทำ **E0 Baseline** ด้วย **YOLO11n (CNN + NMS)**
- Art ทำ **E2** ด้วย **RT-DETR-L (CNN + Vision Transformer, End-to-End ไม่ต้องใช้ NMS)** เพื่อเทียบสถาปัตยกรรม CNN vs Transformer บนบอร์ดที่ไม่เคยเห็นมาก่อน พร้อมทดสอบเพิ่มความละเอียด `640 px → 1024 px`

## 2. ผลลัพธ์บน Test Set (Board-Disjoint)

| การทดลอง | โมเดล | ขนาด | Epochs | P | R | F1 | mAP50 | mAP50-95 | FPS | แพลตฟอร์ม |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **E0** (ฉัตร) | YOLO11n (early stop) | 640 | 22 | 0.373 | 0.209 | 0.257 | 0.196 | 0.063 | 14.0 | Apple M2 |
| **E0_full50** (ฉัตร) | YOLO11n (`patience=0`) | 640 | 50 | 0.465 | 0.335 | 0.353 | **0.296** | **0.104** | 11.9 | Apple M2 |
| **E2_rtdetr** (Art) | RT-DETR-L (`AdamW, FP32, batch=8`) | 640 | 50 | 0.199 | 0.308 | 0.058 | 0.067 | 0.027 | 9.73 | Colab Pro T4 (~81m) |
| **E2_rtdetr_1024** (Art) | RT-DETR-L (`AdamW, FP32, batch=4`) | 1024 | 50 | 0.000 | 0.003 | 0.000 | 0.000 | 0.000 | 5.75 | Kaggle T4 x2 (~181m) |

- **รายคลาส `E2_rtdetr` (640 px):** `missing_hole` เด่นสุด (**Recall 86.1%**, `AP50 = 0.273`), `short` (`0.054`), `mouse_bite` (`0.035`), `open_circuit` (`0.023`), `spur` (`0.012`), `spurious_copper` (`0.004`)

## 3. ประเด็นสำคัญเอาไว้เล่าให้เพื่อน / ตอบอาจารย์
1. **ทำไม YOLO11n ชนะ RT-DETR-L บน 420 รูป:** `YOLO11n` (2.6M params) มี CNN inductive bias สูง เรียนจาก 5 บอร์ดได้ไวกว่า `RT-DETR-L` (32M params) ที่ต้องใช้ข้อมูลหลากหลายและ epoch มากกว่า (100–200+ epochs) เพื่อให้ Self-Attention + Hungarian Matching ลู่เข้า
2. **ทำไม 1024 px (`batch=4`) ไม่ลู่เข้า:** ขยายภาพเป็น 1024 px เพิ่ม token 2.56 เท่าแต่ต้องบีบ `batch=4` ใน VRAM 15 GB ทำให้ gradient แกว่งและจับคู่ Hungarian ไม่ติดภายใน 50 epochs
3. **ทำไม mAP ต่ำกว่าเปเปอร์ PKU-PCB (>90%):** เปเปอร์ส่วนใหญ่สุ่มแบ่งระดับรูป (บอร์ดเดิมอยู่ทั้ง train & test) แต่ทีมเราแบ่งแบบ **board-disjoint** ซึ่งสะท้อนการใช้งานจริงได้ซื่อสัตย์กว่า

## 4. เอกสารประกอบในโปรเจกต์
- Literature Review 2 เปเปอร์ (IEEE Xplore): `docs/art_literature.md` + PDF เต็มใน `docs/papers/`
- สูตรเทรน & แผน Ablation: `docs/art_rtdetr_recipe.md`
- รายงาน Model Understanding & Analysis ฉบับเต็ม: `docs/art_model_and_analysis.md`
- ฉบับ HTML เปิดโชว์เพื่อนได้เลย: `docs/art_summary_th.html`
