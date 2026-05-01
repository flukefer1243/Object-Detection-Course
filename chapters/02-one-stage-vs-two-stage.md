# บทที่ 2 — One-stage vs Two-stage Object Detection

> ⏱ เวลาประมาณ 15 นาที
> 🎯 **เป้าหมาย:** เข้าใจว่าโมเดล Object Detection แบ่งเป็น 2 สาย, รู้ trade-off ระหว่างความเร็วกับความแม่นยำ, และรู้ว่าทำไม YOLO ถึงอยู่ในสาย "One-stage"

---

## 2.1 สองสายของ Object Detection

โมเดล Object Detection แบ่งเป็น 2 สายใหญ่ๆ ตามจำนวน *"ขั้นตอน (stage)"* ที่ใช้คิด

![One vs Two stage](images/slide-06.png)

| | **Two-stage Detection** | **One-stage Detection** |
|---|---|---|
| **คำอุปมา** | "หาก่อนว่าน่าจะมีของตรงไหน → ค่อยตอบว่าคืออะไร" | "เห็นปุ๊บ ตอบปั๊บ พร้อมกันทุกอย่าง" |
| **จำนวนขั้นตอน** | 2 ขั้น | 1 ขั้น (single forward pass) |
| **ความเร็ว** | ช้ากว่า | เร็วกว่ามาก |
| **ความแม่นยำ** | สูงกว่า (ในงานละเอียด) | ตามทันแล้วในรุ่นใหม่ๆ |
| **เหมาะกับงาน** | งานที่ต้องการความแม่นยำสูง เช่น ภาพการแพทย์ | งานที่ต้องการ real-time เช่น กล้องวงจรปิด, รถยนต์ |
| **ตัวอย่าง** | R-CNN, Fast R-CNN, **Faster R-CNN**, Mask R-CNN | **YOLO**, SSD, RetinaNet |

> 💡 **Mental model สั้นๆ:** Two-stage เหมือนเด็กตรวจข้อสอบ 2 รอบ — เลยช้าแต่แม่น One-stage เหมือนคนตอบเร็ว — ผิดบ้าง แต่ทันสถานการณ์

> 📝 **คำเฉพาะที่จะเจอในบทนี้** ที่ยังไม่ต้องเข้าใจลึก — แค่รับรู้ก่อน:
> - **Single forward pass** = การส่งข้อมูลผ่าน neural network 1 รอบ (ดูใน[บทที่ 5](05-how-yolo-learns.md))
> - **RoI Pooling** = วิธีแปลง region ที่ขนาดต่างกันให้กลายเป็น feature size เท่ากันก่อนเข้า classifier
> - **RPN (Region Proposal Network)** = neural network ที่เรียนรู้การเสนอ bounding box เอง (แทน Selective Search)

---

## 2.2 Two-stage Detection — ตัวอย่าง R-CNN

![R-CNN](images/slide-07.png)

**R-CNN** (Regions with CNN features) ของ Girshick, Donahue, Darrell, Malik (CVPR 2014) เป็นต้นแบบของสาย Two-stage

### ขั้นตอนการทำงานของ R-CNN

```mermaid
flowchart LR
    A["1. Input image"] --> B["2. Region Proposals<br/>(~2,000 boxes)"]
    B --> C["3. CNN features<br/>(รันทีละ box)"]
    C --> D["4. Classify<br/>+ refine box"]
```

1. **Input image** — รูปต้นทาง 1 รูป
2. **Region proposals** — ใช้อัลกอริทึม **Selective Search** หาบริเวณที่ "น่าจะมีของ" ออกมาประมาณ **2,000 กล่อง**
3. **Compute CNN features** — รันแต่ละ box ผ่าน CNN เพื่อสกัด feature
4. **Classify regions** — เอา feature ไปจำแนกว่าเป็น class อะไร, ปรับขอบเขตกล่องให้พอดี

### ทำไม R-CNN ถึง "ช้า"?

- ต้องรัน CNN **2,000 ครั้ง ต่อ 1 รูป** 😱
- ตาม [Fast R-CNN paper](https://arxiv.org/abs/1504.08083) (Girshick 2015) §1: R-CNN ใช้เวลาประมาณ **47 วินาที/ภาพ บน GPU** ในขั้น test (ยังไม่นับเวลา Selective Search proposal generation บน CPU)
- ฝึกยาก เพราะต้อง train หลาย stage แยกกัน

### พัฒนาการของ Two-stage

| โมเดล | ปี | ปรับปรุง |
|---|---|---|
| **R-CNN** | 2014 | Original — ช้าสุด ([arXiv:1311.2524](https://arxiv.org/abs/1311.2524)) |
| **Fast R-CNN** | 2015 | รัน CNN ครั้งเดียวแล้วใช้ RoI Pooling — เร็วขึ้น **9 เท่า train, 213 เท่า test** ([arXiv:1504.08083](https://arxiv.org/abs/1504.08083)) |
| **Faster R-CNN** | 2015 | แทน Selective Search ด้วย **Region Proposal Network (RPN)** ที่เรียนรู้ proposals เอง ([arXiv:1506.01497](https://arxiv.org/abs/1506.01497)) |
| **Mask R-CNN** | 2017 | เพิ่มหัวสำหรับ Instance Segmentation ([arXiv:1703.06870](https://arxiv.org/abs/1703.06870)) |

📺 **คลิปแนะนำ:** ค้น *"R-CNN Fast Faster RCNN explained"* บน YouTube หรือดูจาก [Stanford Online channel](https://www.youtube.com/@stanfordonline) (CS231n)

---

## 2.3 One-stage Detection — ตัวอย่าง YOLO

![One stage](images/slide-08.png)

**YOLO (You Only Look Once)** ของ Joseph Redmon (2016) เป็นต้นกำเนิดของสาย One-stage

### หลักการของ YOLO ในประโยคเดียว

> **"มองภาพแค่ครั้งเดียว ก็ทำนาย bounding boxes + class ได้พร้อมกันหมด"**

### ขั้นตอนแบบ YOLO

```mermaid
flowchart TD
    A["Input image"] --> B["<b>CNN รันทั้งภาพรอบเดียว</b><br/>• แบ่งภาพเป็น grid (S × S เซลล์)<br/>• แต่ละเซลล์ทำนาย bbox + confidence<br/>• แต่ละเซลล์ทำนาย class probabilities"]
    B --> C["Final detections<br/>(เสร็จใน 1 forward pass)"]
    style B fill:#dbeafe,stroke:#3b82f6,stroke-width:2px,color:#000
```

### ความเร็วของ YOLO ดั้งเดิม (Redmon 2016)

| โมเดล | ความเร็ว | mAP บน VOC 2007 |
|---|---|---|
| **YOLO** | 45 FPS | 63.4% |
| **Fast YOLO** | 155 FPS 🚀 | 52.7% |
| Faster R-CNN VGG-16 | 7 FPS | 73.2% |

> 📝 **mAP** (mean Average Precision) = คะแนนความแม่นโดยรวมของ object detection (สูง = ดี) — รายละเอียดจะอธิบายใน[บทที่ 8](08-evaluation-metrics.md). **VOC 2007** = ชุดข้อมูล benchmark ของ PASCAL Visual Object Classes Challenge ปี 2007 (20 classes)

> 📚 **Paper หลัก:** Redmon, Divvala, Girshick, Farhadi (2016). *You Only Look Once: Unified, Real-Time Object Detection.* CVPR 2016. [arXiv:1506.02640](https://arxiv.org/abs/1506.02640)

YOLO ทำได้เร็วถึง **155 ภาพต่อวินาที** ในขณะที่ Faster R-CNN ทำได้ ~7 FPS — **เร็วกว่า 20+ เท่า** นี่คือเหตุผลที่ YOLO กลายเป็นมาตรฐานของอุตสาหกรรมที่ต้องการ real-time detection

---

## 2.4 เปรียบเทียบเชิงสัญชาตญาณ

```mermaid
flowchart LR
    subgraph TS["Two-stage (R-CNN family)"]
        direction LR
        I1["📷"] --> S1["🔍 ขั้น 1<br/>'ตรงนี้มีของ'<br/>(proposal)"]
        S1 --> S2["🔍 ขั้น 2<br/>'อ๋อ มันคือหมา'<br/>(classify)"]
    end
```

```mermaid
flowchart LR
    subgraph OS["One-stage (YOLO)"]
        direction LR
        I2["📷"] --> S3["🧠 ขั้นเดียว<br/>'ตรงนี้มีหมา, ตรงนี้มีแมว,<br/>ตรงนี้มีคน' (พร้อมกัน)"]
    end
```

### เลือกใช้แบบไหนดี?

| สถานการณ์ | แนะนำ |
|---|---|
| ระบบกล้อง CCTV real-time | **One-stage (YOLO)** |
| รถยนต์ไร้คนขับ (latency สำคัญมาก) | **One-stage (YOLO)** |
| ตรวจวัตถุชิ้นเล็กๆ ในภาพ X-ray | **Two-stage (Faster R-CNN, Mask R-CNN)** |
| งานวิจัยที่ต้องการ mAP สูงสุด | **Two-stage** (เดิม) — แต่ปัจจุบัน YOLO รุ่นใหม่ก็ทันแล้ว |
| Mobile / Edge device | **One-stage (YOLO)** — มี variant เล็กอย่าง YOLO11n |

> ⚠️ **Note:** ตั้งแต่ YOLOv5 ขึ้นไป ความแม่นยำของ YOLO ใกล้เคียงหรือแซง Two-stage ในหลาย benchmark — *"One-stage = ช้ากว่าแต่แม่นกว่า"* ไม่จริงเสมอไป YOLO11x ปัจจุบันทำ mAP@50-95 = 54.7 บน COCO ([Ultralytics docs](https://docs.ultralytics.com/models/yolo11/#performance-metrics)) สูงกว่า Faster R-CNN รุ่น classic ที่อยู่ราว ~37-40

---

## 2.5 Diagram สรุป

```mermaid
flowchart TD
    OD["<b>Object Detection</b>"]
    OD --> TS["<b>Two-stage</b><br/>• แม่น<br/>• ช้า<br/>• 2 ขั้น"]
    OD --> OS["<b>One-stage</b><br/>• เร็ว<br/>• Real-time<br/>• 1 ขั้น"]
    TS --> R1["R-CNN<br/>(2014)"]
    TS --> R2["Fast R-CNN<br/>(2015)"]
    TS --> R3["Faster R-CNN<br/>(2015)"]
    OS --> Y1["<b>YOLO ⭐</b><br/>(2016+)"]
    OS --> SSD["SSD<br/>(2016)"]
    OS --> RN["RetinaNet<br/>(2017)"]
    style Y1 fill:#fef3c7,stroke:#f59e0b,stroke-width:3px,color:#000
```

---

## 🎓 สรุปบทนี้ (TL;DR)

1. **Two-stage** = หา region ก่อน → จำแนก ทีหลัง (ช้าแต่แม่น) ตัวแทน: Faster R-CNN
2. **One-stage** = ทำพร้อมกันในรอบเดียว (เร็วแต่อาจแม่นน้อยกว่า) ตัวแทน: **YOLO**
3. R-CNN ดั้งเดิมใช้ Selective Search สร้าง ~2,000 region proposals — ช้า ~47 วิ/ภาพ
4. YOLO ดั้งเดิมทำได้ **45–155 FPS** เร็วกว่า Faster R-CNN เกือบ 20 เท่า
5. ในงานจริงที่ต้องการ real-time → เลือก **One-stage** (YOLO) เป็นค่าเริ่มต้น

---

## 📚 อ่านต่อ

- Survey: *Object Detection in 20 Years* — [arXiv:1905.05055](https://arxiv.org/abs/1905.05055)
- Comparative study: *Speed/accuracy trade-offs* — [arXiv:1611.10012](https://arxiv.org/abs/1611.10012)
- Roboflow blog: [What is R-CNN?](https://blog.roboflow.com/what-is-r-cnn/)

---

| | |
|---|---|
| ⬅️ ก่อนหน้า | [บทที่ 1 — AI/CV/Object Detection](01-ai-cv-object-detection.md) |
| ➡️ ถัดไป | [บทที่ 3 — รู้จัก YOLO](03-yolo-overview.md) |
