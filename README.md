# การตรวจจับวัตถุในภาพด้วยอัลกอริทึม YOLO

> **Digital Image Processing — Object Detection with YOLO**
> Department of Computer Science and Information Technology, Naresuan University
> Multimedia Analysis and Discovery (MAD) Lab

คอร์สนี้สรุปจากการบรรยาย 2 ชั่วโมงเต็ม เปลี่ยนเป็น **chapter อ่านย้อนหลัง** เพื่อให้นิสิตที่ไม่มีพื้นฐานด้าน Computer Vision และ AI สามารถตามอ่านและทดลองทำตามได้ทุกที่ทุกเวลา ทุกบทมีคำอธิบายเข้าใจง่าย พร้อม **แหล่งอ้างอิง paper และ doc ทางการ** เพื่อให้ไปอ่านต่อในเชิงลึกได้

---

## 🎯 ผลลัพธ์การเรียนรู้ (Learning Outcomes)

หลังจบคอร์สนี้ นิสิตจะสามารถ

1. อธิบายได้ว่า **AI, Machine Learning, Deep Learning, Computer Vision** ต่างกันอย่างไร
2. แยกประเภทงาน CV ได้ — Classification / Localization / **Object Detection** / Segmentation
3. เข้าใจหลักการของโมเดล YOLO (You Only Look Once) และความต่างระหว่าง **One-stage กับ Two-stage detector**
4. **ใช้ Pre-trained YOLO** ตรวจจับวัตถุในภาพจริงด้วย Python (Ultralytics)
5. **เตรียมชุดข้อมูล (dataset)** ของตัวเอง พร้อม annotation ผ่าน Roboflow
6. **ฝึกฝน (train) โมเดล YOLO** ด้วยชุดข้อมูลจำเพาะของตัวเอง
7. **ประเมินผลโมเดล** ด้วย Precision, Recall, F1, mAP และอ่าน Confusion Matrix ได้
8. **วิเคราะห์ปัญหา** Overfitting / Underfitting และรู้วิธีปรับปรุงโมเดล

---

## 📚 สารบัญ (Table of Contents)

| บท | หัวข้อ | เวลาประมาณ |
|---|---|---|
| [00](chapters/00-introduction.md) | ภาพรวมคอร์ส และการเตรียมเครื่องมือ | 10 นาที |
| [01](chapters/01-ai-cv-object-detection.md) | AI, Computer Vision และ Object Detection คืออะไร | 15 นาที |
| [02](chapters/02-one-stage-vs-two-stage.md) | โมเดล Object Detection: One-stage vs Two-stage | 15 นาที |
| [03](chapters/03-yolo-overview.md) | รู้จัก YOLO — You Only Look Once | 20 นาที |
| [04](chapters/04-pretrained-yolo-lab.md) | 🧪 Lab: ลองใช้ Pre-trained YOLO | 20 นาที |
| [05](chapters/05-how-yolo-learns.md) | Neural Network และ YOLO เรียนรู้ได้อย่างไร | 20 นาที |
| [06](chapters/06-data-preparation-roboflow.md) | เตรียมข้อมูลสำหรับ YOLO ด้วย Roboflow | 25 นาที |
| [07](chapters/07-training-custom-yolo.md) | 🧪 Lab: ฝึกฝน YOLO ด้วยชุดข้อมูลของตัวเอง | 30 นาที |
| [08](chapters/08-evaluation-metrics.md) | ประเมินผลโมเดล — Precision, Recall, mAP | 20 นาที |
| [09](chapters/09-improve-model.md) | ปรับปรุงประสิทธิภาพโมเดล | 15 นาที |

> 💡 **แนะนำให้เรียนตามลำดับ** บทที่ 4 และ 7 เป็นแลปลงมือทำที่ต้องเปิด Google Colab ตามไปด้วย

---

## 🛠 เครื่องมือที่ใช้ในคอร์ส

| เครื่องมือ | ใช้ทำอะไร | ลิงก์ |
|---|---|---|
| **Google Colab** | รัน Python notebook ฟรี + GPU ฟรี | [colab.research.google.com](https://colab.research.google.com) |
| **Ultralytics YOLO** | Library โมเดล YOLO11 | [docs.ultralytics.com](https://docs.ultralytics.com/) |
| **Roboflow** | Annotate รูป + จัดการ dataset | [roboflow.com](https://roboflow.com) |
| **Python ≥ 3.10** | ภาษาหลักของคอร์ส | [python.org](https://www.python.org/) |

ทุกแลปในคอร์สนี้ทำบน **Google Colab** ดังนั้น **ไม่ต้องลง Python หรือ GPU บนเครื่องตัวเองก็ได้**

---

## 📁 โครงสร้าง Repository

```
my-courses/
├── README.md                    ← คุณอยู่ที่นี่
├── chapters/                    ← เนื้อหา 10 บท
│   ├── 00-introduction.md
│   ├── 01-ai-cv-object-detection.md
│   ├── ...
│   └── images/                  ← รูปประกอบจากสไลด์
└── materials/                   ← วัสดุการสอนต้นฉบับ
    ├── Lab_YOLO.ipynb           ← Notebook ที่ใช้ในแลป
    ├── Cat and Dog dataset.zip  ← ตัวอย่าง dataset
    ├── accident-dataset.zip     ← Dataset สำหรับแลป custom training
    ├── Roboflow Cat and Dog.zip ← Dataset format ของ Roboflow
    ├── football.jpg, outlet.jpg ← รูปทดสอบ pre-trained
    └── การตรวจจับวัตถุในภาพด้วยอัลกอริทึม.pdf  ← สไลด์ต้นฉบับ
```

---

## 📖 แหล่งอ้างอิงหลัก (Primary References)

ตลอดคอร์สนี้อ้างอิงจากแหล่งต่อไปนี้ — ถ้าอยากศึกษาลงลึก แนะนำให้ตามไปอ่าน

- **YOLO original paper** — Redmon et al. 2016, *You Only Look Once: Unified, Real-Time Object Detection*. [arXiv:1506.02640](https://arxiv.org/abs/1506.02640)
- **R-CNN paper** — Girshick et al. 2014. [arXiv:1311.2524](https://arxiv.org/abs/1311.2524)
- **Faster R-CNN paper** — Ren et al. 2015. [arXiv:1506.01497](https://arxiv.org/abs/1506.01497)
- **Ultralytics YOLO11 docs** — [docs.ultralytics.com/models/yolo11/](https://docs.ultralytics.com/models/yolo11/)
- **COCO dataset** — Lin et al. 2014. [cocodataset.org](https://cocodataset.org/)
- **Stanford CS231n** — *Convolutional Neural Networks for Visual Recognition*. [cs231n.stanford.edu](https://cs231n.stanford.edu/)
- **3Blue1Brown — Neural Networks** — [3blue1brown.com/topics/neural-networks](https://www.3blue1brown.com/topics/neural-networks)

---

## 📝 License

เนื้อหาในคอร์สนี้สำหรับการศึกษาเท่านั้น (Educational purpose) ภายใต้ MAD Lab, Department of Computer Science and Information Technology, Naresuan University

---

> 🚀 **เริ่มเรียนที่บทแรก** → [00 — ภาพรวมคอร์สและการเตรียมเครื่องมือ](chapters/00-introduction.md)
