# บทที่ 1 — AI, Computer Vision และ Object Detection คืออะไร

> ⏱ เวลาประมาณ 15 นาที
> 🎯 **เป้าหมาย:** เข้าใจภาพรวมของวงการ AI, แยก Computer Vision ออกเป็นประเภทย่อยได้, รู้ว่า Object Detection ต่างจากงาน CV อื่นยังไง

---

## 1.1 AI — คำใหญ่ที่ครอบคลุมหลายสาขา

**Artificial Intelligence (AI)** คือคำกว้างๆ ที่หมายถึง *"โปรแกรมที่สามารถ **sense (รับรู้), think (คิด), act (กระทำ), และ adapt (ปรับตัว)** ได้"* ภายใน AI ยังมีสาขาย่อยอีกหลายแขนงที่ทับซ้อนกัน

![AI overview](images/slide-03.png)

```mermaid
flowchart TB
    AI["<b>Artificial Intelligence (AI)</b><br/>ปัญญาประดิษฐ์ทั่วไป"]
    AI --> Robotics["Robotics<br/>(หุ่นยนต์)"]
    AI --> CV["Computer Vision<br/>(มองเห็นภาพ)<br/>application area"]
    AI --> ML["Machine Learning (ML)<br/>เครื่องเรียนรู้จากข้อมูล"]
    ML --> DL["Deep Learning (DL)<br/>NN หลายชั้น"]
    DL --> CNN["Convolutional NN (CNN)<br/>NN สำหรับงานภาพ"]
    CV -.->|"CV สมัยใหม่ใช้<br/>ML/DL เป็น engine"| CNN
```

> 💡 **หมายเหตุ:** Computer Vision ดั้งเดิม (ก่อน Deep Learning) ใช้เทคนิคแบบ rule-based เช่น **SIFT, HOG, Edge detection** ซึ่งไม่ใช้ ML แต่ CV **สมัยใหม่ (ตั้งแต่ ~2012, AlexNet)** เกือบทั้งหมดใช้ Deep Learning เป็นเครื่องมือหลัก ดังนั้นในเส้นประนี้ CV จึง "ใช้" CNN/ML เป็น engine

| คำศัพท์ | แปล | ตัวอย่าง |
|---|---|---|
| **AI** | ปัญญาประดิษฐ์ทั่วไป | คำกว้าง — รวมทุกอย่างด้านล่าง |
| **Machine Learning (ML)** | เครื่องเรียนรู้จากข้อมูล | Spam filter, แนะนำหนัง Netflix |
| **Deep Learning (DL)** | ML แบบใช้ Neural Network ลึกหลายชั้น | ChatGPT, Image generation |
| **Computer Vision (CV)** | สอนคอมให้ "มองเห็น" รูปภาพ/วิดีโอ | YOLO, Face ID, รถยนต์ไร้คนขับ |
| **Robotics** | หุ่นยนต์ที่ทำงานในโลกจริง | แขนกลในโรงงาน, หุ่นยนต์ดูดฝุ่น |

> 📚 **อ้างอิง:** Russell & Norvig, *Artificial Intelligence: A Modern Approach* (4th ed., 2020) — ตำราเรียน AI ที่ใช้กันทั่วโลก

**สรุปสั้น:** ในคอร์สนี้เราโฟกัสที่ **Computer Vision** ซึ่งเป็นสาขาย่อยของ AI ที่ใช้ Deep Learning เป็นหลัก

---

## 1.2 Computer Vision — สอนคอมให้ "มองเห็น"

Computer Vision (CV) คือสาขาที่ทำให้คอมพิวเตอร์เข้าใจรูปภาพและวิดีโอ ในแง่ของงาน CV แบ่งได้เป็น **4 ประเภทหลัก** ตามลำดับความยาก

![CV types](images/slide-04.png)

### 🔍 เปรียบเทียบ 4 ประเภทงาน CV

| ประเภท | คำตอบของโมเดล | ความยาก | ตัวอย่างจริง |
|---|---|---|---|
| **1. Classification** | "รูปนี้คือ *แมว*" | ⭐ | Google Photos จัดอัลบั้มให้อัตโนมัติ |
| **2. Classification + Localization** | "*แมว* อยู่ตรงนี้ (1 กล่อง)" | ⭐⭐ | App ตัด background รูปคน |
| **3. Object Detection** ⭐ คอร์สนี้ | "ในรูปมี *แมว*, *หมา*, *เป็ด* — แต่ละตัวอยู่ตรงนี้" | ⭐⭐⭐ | กล้องวงจรปิด, รถยนต์ไร้คนขับ |
| **4. Semantic Segmentation** | "บอก pixel ทุกตัวว่าเป็นประเภทอะไร (แต่ไม่แยก instance)" | ⭐⭐⭐⭐ | ตัด background, scene parsing |
| **5. Instance Segmentation** | "บอกได้ระดับ pixel + แยกแต่ละตัวออกจากกัน" | ⭐⭐⭐⭐⭐ | Photoshop "Select Subject", Tesla self-driving |

> 📐 **ความต่างระหว่าง Semantic vs Instance Segmentation:** ถ้าในรูปมี **หมา 3 ตัว** ติดกัน — Semantic จะระบายสี "หมา" เหมือนเป็น blob เดียว, Instance จะแยก 3 blob ออกจากกัน

### ทำไม Object Detection ถึงยาก?

- ❓ **ไม่รู้ล่วงหน้าว่ามีกี่วัตถุ** — Classification รู้ว่าจะตอบ 1 label แต่ Detection อาจมี 0, 1, 10, 100 วัตถุก็ได้
- ❓ **วัตถุซ้อนทับกัน** — คนซ้อนคน, รถซ้อนรถ
- ❓ **ขนาดต่างกันมาก** — รถใกล้กล้องกับรถไกลๆ ต่างกันหลายเท่า
- ❓ **ต้องบอกตำแหน่งด้วย** ไม่ใช่แค่ป้ายชื่อ

> 📚 **อ้างอิง:** Stanford CS231n Lecture 11 — *Detection and Segmentation*: [cs231n.stanford.edu/slides/2018/cs231n_2018_lecture11.pdf](https://cs231n.stanford.edu/slides/2018/cs231n_2018_lecture11.pdf)

📺 **คลิปแนะนำ:** ค้น *"CS231n Detection Segmentation"* บน YouTube (มี lecture ของ Stanford ฟรีทั้งคอร์ส) → [Stanford Online channel](https://www.youtube.com/@stanfordonline)

---

## 1.3 Object Detection ทำอะไรได้บ้าง? (Real-world applications)

![Use cases](images/slide-05.png)

Object Detection ถูกใช้ในงานจริงหลากหลาย ไม่ใช่แค่แลปวิจัย

### 🚗 ขนส่ง / จราจร
- **อ่านป้ายทะเบียนรถ (License Plate Recognition)** — ใช้ในด่านเก็บค่าผ่านทาง, ลานจอดรถ
  - งานวิจัยไทย: [วารสารวิชาการ ม.ราชภัฏพระนคร](https://ph02.tci-thaijo.org/index.php/JIST/article/view/249271)
- **ตรวจจับรถยนต์/ผู้โดยสาร** — ระบบ ADAS (Advanced Driver Assistance System) ในรถยนต์ Tesla, Honda Sensing

### 🏗 ความปลอดภัย / อุตสาหกรรม
- **ตรวจอุปกรณ์เซฟตี้ที่ไซต์ก่อสร้าง** — ตรวจว่าคนงานใส่หมวกนิรภัย/รองเท้านิรภัยครบหรือไม่
  - งานวิจัยไทย: [วารสาร NCCE](https://conference.thaince.org/index.php/ncce30/article/view/3945)
- **ตรวจสอบสายการผลิต** — หาชิ้นงานที่บกพร่อง

### 🏥 การแพทย์
- **ตรวจรอยโรคในภาพ X-ray / CT scan** — ตรวจหามะเร็ง, นิ่วในไต, ฟันผุ
  - งานวิจัย: [BMC Research Notes 2024 — YOLO ใน X-ray ทันตกรรม](https://doi.org/10.1186/s12880-024-01338-w)
- **นับเซลล์ในกล้องจุลทรรศน์** — ลดงานของนักพยาธิวิทยา

### 🛒 ค้าปลีก / Retail
- **นับคนเข้าออกร้าน** — วิเคราะห์ behavior ลูกค้า
- **Self-checkout** ที่ Amazon Go — ใช้ CV ตรวจว่าหยิบของอะไรไปบ้าง

### 🌾 เกษตร
- **ตรวจโรคพืช** จากภาพใบไม้
- **นับผลไม้บนต้น** เพื่อประเมินผลผลิต

> 💡 **Insight สำหรับคุณ:** เกือบทุกอุตสาหกรรมมีปัญหาที่ Object Detection ช่วยได้ ลองคิดดูว่าในชีวิตประจำวันของคุณ มีอะไรที่เห็นด้วยตา → มาแยกประเภทและนับได้ ถ้ามี → นั่นคือโอกาสของ Object Detection

---

## 1.4 ตำแหน่งของ YOLO ในแผนผังนี้

> **YOLO = Object Detection model ที่ใช้ Deep Learning (CNN)**

```mermaid
flowchart TD
    AI[AI] --> ML[Machine Learning]
    ML --> DL[Deep Learning]
    DL --> CNN[Convolutional Neural Network]
    CNN --> OD[Object Detection]
    OD --> TS["<b>Two-stage</b><br/>R-CNN, Fast R-CNN, Faster R-CNN"]
    OD --> OS["<b>One-stage</b><br/>YOLO ⭐ (เรียนคอร์สนี้)<br/>SSD, RetinaNet"]
    style OS fill:#fef3c7,stroke:#f59e0b,stroke-width:3px,color:#000
```

ในบทถัดไปเราจะเจาะลึกความต่างระหว่าง **Two-stage** กับ **One-stage detector** และทำไม YOLO ถึงโดดเด่น

---

## 🎓 สรุปบทนี้ (TL;DR)

1. **AI ครอบคลุม ML ครอบคลุม DL** — Deep Learning เป็นส่วนหนึ่งของ Machine Learning, ML เป็นส่วนหนึ่งของ AI
2. **Computer Vision** มี 5 ระดับงาน: Classification → Localization → Detection → Semantic Segmentation → Instance Segmentation
3. **Object Detection** ตอบ 2 อย่างพร้อมกัน: *"คืออะไร"* + *"อยู่ตรงไหน"* สำหรับวัตถุหลายตัวในรูปเดียว
4. ถูกใช้จริงในวงการขนส่ง, ก่อสร้าง, การแพทย์, ค้าปลีก, เกษตร
5. **YOLO** เป็น Object Detection model ในตระกูล **One-stage** (จะเข้าใจในบทถัดไป)

---

## 📚 อ่านต่อ (Further Reading)

- 📄 Stanford CS231n notes: [cs231n.github.io](https://cs231n.github.io/)
- 📄 Survey paper: *Object Detection in 20 Years: A Survey* — [arXiv:1905.05055](https://arxiv.org/abs/1905.05055)
- 📺 [Two Minute Papers](https://www.youtube.com/@TwoMinutePapers) — channel สรุป paper เป็นคลิปสั้นๆ

---

| | |
|---|---|
| ⬅️ ก่อนหน้า | [บทที่ 0 — ภาพรวมคอร์ส](00-introduction.md) |
| ➡️ ถัดไป | [บทที่ 2 — One-stage vs Two-stage](02-one-stage-vs-two-stage.md) |
