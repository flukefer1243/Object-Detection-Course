# บทที่ 3 — รู้จัก YOLO (You Only Look Once)

> ⏱ เวลาประมาณ 20 นาที
> 🎯 **เป้าหมาย:** เข้าใจหลักคิด "มองภาพครั้งเดียว", รู้ประวัติของ YOLO ทั้ง 11 เวอร์ชัน, รู้ว่า Pre-trained YOLO คืออะไร และเลือกขนาดโมเดลให้เหมาะกับงาน

---

## 3.1 หลักคิดของ YOLO

YOLO = **Y**ou **O**nly **L**ook **O**nce — *"มองภาพครั้งเดียว ก็รู้หมด"*

![YOLO grid](images/slide-08.png)

### ขั้นตอนของ YOLO ดั้งเดิม (v1, Redmon 2016)

```mermaid
flowchart LR
    A["Input image<br/>🖼"] --> B["Grid S×S<br/>(7×7 ใน v1)"]
    B --> C["Predictions<br/>bbox + class<br/>ทุกเซลล์"]
```

แต่ละขั้น

| ขั้น | ทำอะไร |
|---|---|
| 1. Input image | รูปต้นทาง (เช่น 448×448) |
| 2. Grid S×S | แบ่งภาพเป็น 7×7 = 49 เซลล์ |
| 3. Predictions | แต่ละเซลล์ทำนาย bbox + confidence + class probabilities |

ในเวอร์ชัน 1, YOLO ทำงานแบบนี้:
1. แบ่งภาพเป็น **grid 7×7 = 49 เซลล์**
2. แต่ละเซลล์ทำนาย:
   - **B bounding boxes** (กล่องล้อมวัตถุ) แต่ละกล่องมี (x, y, w, h, confidence)
   - **C class probabilities** (ความน่าจะเป็นของแต่ละ class)
3. รวมผลลัพธ์ทั้งหมด ใช้ **Non-Maximum Suppression (NMS)** ตัดกล่องที่ซ้อนทับกัน

### เปรียบเทียบกับ R-CNN

| ขั้นตอน | R-CNN | YOLO |
|---|---|---|
| รัน CNN | ~2,000 ครั้ง/ภาพ | **1 ครั้ง/ภาพ** |
| เวลา/ภาพ | ~47 วิ | ~22 ms (45 FPS) |
| ฝึกง่าย/ยาก | ฝึกหลาย stage แยกกัน | End-to-end ครั้งเดียว |

> 📚 **Paper หลัก:** Redmon, J., Divvala, S., Girshick, R., Farhadi, A. (2016). *You Only Look Once: Unified, Real-Time Object Detection.* CVPR 2016. [arXiv:1506.02640](https://arxiv.org/abs/1506.02640)

📺 **คลิปแนะนำ (อธิบาย YOLO ละเอียด):** ค้น *"YOLO algorithm explained"* บน YouTube — [Aladdin Persson channel](https://www.youtube.com/@AladdinPersson) มี deep-dive ละเอียดมาก

---

## 3.2 ประวัติ YOLO — จาก v1 ถึง v11

![YOLO timeline](images/slide-09.png)

YOLO มีพัฒนาการอย่างต่อเนื่องตั้งแต่ปี 2016 จนถึงปัจจุบัน — **มี main generation 11 รุ่น (v1 → v11) และ variants อีกหลายตัว** ในเวลา ~8 ปี

> 💡 **ไม่ต้องเข้าใจคำเฉพาะทุกคำในตาราง** — ดูเฉยๆ เพื่อรับรู้ว่า YOLO มีพัฒนาการต่อเนื่อง รุ่นใหม่จะเร็วและแม่นกว่ารุ่นเก่า ในคอร์สนี้เราจะใช้ YOLO11 อย่างเดียว

| เวอร์ชัน | ปี | ทีมพัฒนา | จุดเด่น |
|---|---|---|---|
| **YOLOv1** | 2016 | Redmon, Divvala, Girshick, Farhadi | ต้นกำเนิด — single-shot detection [arXiv](https://arxiv.org/abs/1506.02640) |
| **YOLOv2 / YOLO9000** | 2016 (CVPR 2017) | Redmon, Farhadi | Anchor boxes, BatchNorm, จำได้ 9,000 classes [arXiv](https://arxiv.org/abs/1612.08242) |
| **YOLOv3** | 2018 | Redmon, Farhadi | Multi-scale detection, Darknet-53 backbone [arXiv](https://arxiv.org/abs/1804.02767) |
| **YOLOv4** | Apr 2020 | Alexey Bochkovskiy | Mosaic augmentation, "bag of freebies" [arXiv](https://arxiv.org/abs/2004.10934) |
| **YOLOv5** | Jun 2020 | Glenn Jocher (Ultralytics) | PyTorch-native, ใช้ง่ายมาก [GitHub](https://github.com/ultralytics/yolov5) |
| **PP-YOLO** | 2020 | Baidu | Optimization-focused [arXiv](https://arxiv.org/abs/2007.12099) |
| **YOLOR / YOLOX** | 2021 | Chien-Yao Wang / Megvii | Decoupled head, anchor-free |
| **YOLOv6** | 2022 | Meituan | Industrial-focused [arXiv](https://arxiv.org/abs/2209.02976) |
| **YOLOv7** | 2022 | Wang et al. (v4 authors) | E-ELAN architecture [arXiv](https://arxiv.org/abs/2207.02696) |
| **YOLOv8** | Jan 2023 | Ultralytics | Anchor-free, รองรับ detect/seg/pose/cls |
| **YOLOv9** | 2024 | Wang et al. | Programmable Gradient Information [arXiv](https://arxiv.org/abs/2402.13616) |
| **YOLOv10** | 2024 | Tsinghua University | NMS-free training [arXiv](https://arxiv.org/abs/2405.14458) |
| **YOLO11** ⭐ | 2024 | Ultralytics | C3k2 + C2PSA attention [Docs](https://docs.ultralytics.com/models/yolo11/) |
| **YOLO-World** | 2024 | Tencent | Open-vocabulary (text-prompted) detection |
| **YOLO-NAS** | 2023 | Deci AI | Neural Architecture Search optimized |

> 💡 **เกร็ดน่ารู้:** Joseph Redmon ผู้สร้าง YOLO ดั้งเดิม **ประกาศหยุดทำวิจัย Computer Vision ในปี 2020** ผ่าน Twitter โดยให้เหตุผลว่ากังวลผลกระทบทางจริยธรรม (military use, privacy concerns) ทำให้ YOLO ตั้งแต่ v4 เป็นต้นมาพัฒนาโดยทีมอื่น และ Ultralytics ก็กลายเป็นทีมหลักที่ทำให้ YOLO เป็น industry standard

📺 **คลิปแนะนำ (สรุป history):** ค้น *"evolution of YOLO"* บน YouTube — มี content ดีๆ จาก [Roboflow](https://www.youtube.com/@Roboflow) และ [LearnOpenCV](https://www.youtube.com/@LearnOpenCV)

> 📚 **Reference:** Roboflow — [Guide to YOLO Models](https://blog.roboflow.com/guide-to-yolo-models/) | LearnOpenCV — [Mastering All YOLO Models](https://learnopencv.com/mastering-all-yolo-models/)

**ในคอร์สนี้เราใช้ YOLO11** ซึ่งเป็น state-of-the-art ของ Ultralytics ในขณะที่เขียน

---

## 3.3 Pre-trained YOLO — เริ่มต้นโดยไม่ต้องเทรนเองตั้งแต่ศูนย์

![Pretrained YOLO](images/slide-10.png)

### Pre-trained model คืออะไร?

> **Pre-trained model** = โมเดลที่ถูกฝึกฝน (train) มาแล้วบน dataset ขนาดใหญ่ พร้อมใช้งานทันที

YOLO ที่ Ultralytics แจกให้ใช้ฟรีถูก **pre-train บนชุดข้อมูล COCO** (Common Objects in Context)

### COCO Dataset — มาตรฐานของวงการ

| ข้อมูล | จำนวน |
|---|---|
| รูปทั้งหมด | ~330,000 รูป |
| Train images (Train2017) | **118,287 รูป** |
| Val images (Val2017) | 5,000 รูป |
| Test images (test-dev2017 — subset ที่ใช้ leaderboard) | 20,288 รูป |
| Object instances (annotated) | ~860,000+ ชิ้น (ตัวเลข 883,331 จาก paper Lin 2014) |
| Categories (classes) | **80 classes** |

> 📚 **อ้างอิง:** Lin, T.-Y. et al. (2014). *Microsoft COCO: Common Objects in Context.* ECCV 2014. [arXiv:1405.0312](https://arxiv.org/abs/1405.0312) | Official: [cocodataset.org](https://cocodataset.org/)

### 80 Classes ของ COCO

แบ่งเป็นกลุ่มกว้างๆ ดังนี้

- 👤 **Person** — person
- 🚗 **Vehicle** — bicycle, car, motorcycle, airplane, bus, train, truck, boat
- 🦁 **Animal** — bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe
- 🍎 **Food** — banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake
- 🏠 **Furniture** — chair, couch, bed, dining table, toilet
- 💻 **Electronics** — TV, laptop, mouse, keyboard, cell phone
- ⚽ **Sports** — frisbee, skis, snowboard, sports ball, kite, baseball bat, tennis racket
- ... และอีกหลาย class

> 📋 **ดูทั้ง 80 classes ได้ที่:** [Ultralytics COCO docs](https://docs.ultralytics.com/datasets/detect/coco/)

### ทำไมต้องใช้ Pre-trained?

| | 🐌 Train from scratch | 🚀 ใช้ Pre-trained |
|---|---|---|
| **จำนวนรูป** | เป็นแสน | dataset เล็กๆ ก็พอ |
| **GPU** | ต้องใช้แรงๆ หลายตัว | laptop ก็รันได้ |
| **เวลา** | หลายวัน | ไม่กี่ชั่วโมง (fine-tune) |
| **ค่าใช้จ่าย** | สูงมาก | แทบไม่มี |
| **ขนาด weights** | ต้องสร้างเอง | โหลด `.pt` ไม่กี่ MB |

**สรุป:** ใช้ Pre-trained ไปก่อน → ถ้า class ที่ต้องการไม่มี ค่อย **fine-tune** ด้วย dataset ของตัวเอง (บทที่ 7)

---

## 3.4 ขนาดของโมเดล YOLO11 — เลือกอันที่เหมาะกับงาน

![YOLO sizes](images/slide-11.png)

YOLO11 มี 5 ขนาด แต่ละขนาดเทรดออฟระหว่าง **ความเร็ว ↔ ความแม่นยำ**

| โมเดล | ขนาด (params) | mAP@50-95 (COCO) | ความเร็ว (CPU ms) | ความเร็ว (GPU ms) | FLOPs (B) |
|---|---|---|---|---|---|
| **YOLO11n** (nano) | 2.6 M | 39.5 | 56.1 | 1.5 | 6.5 |
| **YOLO11s** (small) | 9.4 M | 47.0 | 90.0 | 2.5 | 21.5 |
| **YOLO11m** (medium) | 20.1 M | 51.5 | 183.2 | 4.7 | 68.0 |
| **YOLO11l** (large) | 25.3 M | 53.4 | 238.6 | 6.2 | 86.9 |
| **YOLO11x** (xlarge) | 56.9 M | 54.7 | 462.8 | 11.3 | 194.9 |

> 📚 **Source:** [Ultralytics YOLO11 — Performance Metrics](https://docs.ultralytics.com/models/yolo11/#performance-metrics) | CPU benchmark = ONNX Runtime, GPU benchmark = Tesla T4 + TensorRT FP16

#### คำเฉพาะในตาราง

| คำ | ความหมาย |
|---|---|
| **params (M)** | จำนวน parameters/weights ของโมเดล หน่วย ล้าน (M = million) — ยิ่งเยอะ โมเดลใหญ่ + แม่นกว่า + กินหน่วยความจำมากกว่า |
| **mAP@50-95** | คะแนนความแม่นบน COCO (อธิบายในบทที่ 8) — สูง = ดี |
| **CPU/GPU ms** | เวลาที่ใช้ inference 1 รูป หน่วย milliseconds — น้อย = เร็ว |
| **FLOPs (B)** | จำนวนการคำนวณที่โมเดลต้องทำ หน่วย billion (พันล้าน) — เยอะ = หนัก |

### เลือกอย่างไรดี?

| ใช้ที่ไหน? | แนะนำ |
|---|---|
| 📱 Mobile / Edge / Raspberry Pi | **YOLO11n** |
| 💻 Laptop CPU | **YOLO11s** |
| 🖥 Desktop GPU (เทรน) | **YOLO11m / l** |
| 🚀 Server, ต้องการ accuracy สูงสุด | **YOLO11x** |
| 🎓 เรียนการสอน / experiment | **YOLO11n หรือ s** (เทรนเร็ว) |

> 💡 **Rule of thumb:** เริ่มที่ YOLO11n หรือ s ก่อนเสมอ — ถ้ายังไม่พอใจกับความแม่นยำ ค่อย step up เป็น m, l, x

### Trade-off ความเร็ว ↔ ความแม่นยำ

| GPU latency (ms) | 1.5 | 2.5 | 4.7 | 6.2 | 11.3 |
|---|---|---|---|---|---|
| **โมเดล** | n | s | m | l | x |
| **mAP@50-95** | 39.5 | 47.0 | 51.5 | 53.4 | 54.7 |
| **คุ้มค่า?** | เร็วสุด | สมดุลดี ⭐ | กลางๆ | ดีพอ | แม่นสุด |

ความสัมพันธ์ระหว่างความเร็วกับความแม่นยำเป็นแบบ **"diminishing returns"** — เพิ่มขนาดโมเดลเป็น 2 เท่า, mAP ขึ้นเล็กน้อย แต่ช้าลงเยอะ

---

## 3.5 พร้อมแล้ว เข้าสู่ Lab แรก

ตอนนี้คุณรู้แล้วว่า:
- ✅ YOLO คืออะไร
- ✅ Pre-trained YOLO คืออะไร
- ✅ COCO มี 80 classes
- ✅ จะเลือก YOLO11n / s / m / l / x ยังไง

ในบทถัดไปเราจะลองใช้ **YOLO11n + Ultralytics library** ตรวจจับวัตถุในรูปจริงๆ ด้วย Python แค่ 3-4 บรรทัด

---

## 🎓 สรุปบทนี้ (TL;DR)

1. **YOLO = "มองภาพครั้งเดียว"** — รัน CNN รอบเดียวก็ได้คำตอบหมด
2. ออกมาแล้ว **11+ เวอร์ชัน** ตั้งแต่ปี 2016 — Joseph Redmon เริ่ม, Ultralytics รับช่วงต่อตั้งแต่ v5
3. **Pre-trained บน COCO** = train มาแล้วบนรูป 118K + 80 classes ใช้ได้ทันที
4. มี 5 ขนาด **n / s / m / l / x** — เลือกตามทรัพยากรและความต้องการความแม่นยำ
5. **Rule:** เริ่มที่ตัวเล็กก่อน ใหญ่ขึ้นเมื่อจำเป็น

---

## 📚 อ่านต่อ

- 📄 YOLO original paper — [arXiv:1506.02640](https://arxiv.org/abs/1506.02640)
- 📄 YOLO architectures review (2024) — [arXiv:2304.00501](https://arxiv.org/abs/2304.00501)
- 📚 Ultralytics YOLO11 docs — [docs.ultralytics.com/models/yolo11/](https://docs.ultralytics.com/models/yolo11/)
- 📚 Ultralytics models index (เปรียบเทียบทุกเวอร์ชัน) — [docs.ultralytics.com/models/](https://docs.ultralytics.com/models/)
- 📺 [Ultralytics YouTube Channel](https://www.youtube.com/@Ultralytics) — official tutorials

---

| | |
|---|---|
| ⬅️ ก่อนหน้า | [บทที่ 2 — One-stage vs Two-stage](02-one-stage-vs-two-stage.md) |
| ➡️ ถัดไป | [บทที่ 4 — 🧪 Lab: ลองใช้ Pre-trained YOLO](04-pretrained-yolo-lab.md) |
