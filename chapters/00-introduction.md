# บทที่ 0 — ภาพรวมคอร์สและการเตรียมเครื่องมือ

> ⏱ เวลาประมาณ 10 นาที | ระดับ: เริ่มต้นจากศูนย์
> 🎯 **เป้าหมาย:** เข้าใจว่าคอร์สนี้สอนอะไร, เตรียมบัญชีและเครื่องมือที่ต้องใช้ให้พร้อม

---

## 📦 สิ่งที่เราจะเรียนในคอร์สนี้

จุดสุดท้ายของคอร์สนี้คือ — **คุณจะสามารถสร้างโปรแกรมตรวจจับวัตถุที่คุณกำหนดเอง** เช่น

- ตรวจจับ "อุบัติเหตุรถยนต์", "ไฟไหม้", "รถยนต์" ในภาพข่าว (เป็นแลปจริงในบทที่ 7)
- ตรวจจับ "หมา/แมว" จากรูปที่ถ่ายเอง
- หรืออะไรก็ได้ที่คุณอยากให้คอมพิวเตอร์ "มองเห็น"

ทั้งหมดนี้ทำผ่านโมเดล **YOLO (You Only Look Once)** ซึ่งเป็นโมเดล Object Detection ที่เร็วและแม่นยำที่สุดตัวหนึ่งของวงการ Computer Vision

---

## 🗺 แผนผังการเรียน (Course Roadmap)

```mermaid
flowchart TD
    A["<b>ส่วนที่ 1: ทฤษฎีพื้นฐาน</b><br/>บท 1 — AI / CV / Object Detection<br/>บท 2 — One-stage vs Two-stage<br/>บท 3 — YOLO และประวัติของมัน"]
    B["<b>ส่วนที่ 2: ลงมือทำครั้งแรก</b><br/>บท 4 — 🧪 Lab: ใช้ Pre-trained YOLO<br/>บท 5 — เบื้องหลัง: Neural Network เรียนรู้อย่างไร"]
    C["<b>ส่วนที่ 3: สร้างโมเดลของตัวเอง</b><br/>บท 6 — เตรียมข้อมูลด้วย Roboflow<br/>บท 7 — 🧪 Lab: Train YOLO custom dataset<br/>บท 8 — ประเมินผล Precision/Recall/mAP<br/>บท 9 — ปรับปรุงโมเดลให้ดีขึ้น"]
    A --> B --> C
```

---

## ✅ เตรียมตัวก่อนเริ่ม (Pre-requisites)

### 1. บัญชี Google (สำหรับ Google Colab + Drive)

เราจะรันโค้ดทั้งหมดบน **Google Colab** ซึ่งเป็น **Jupyter Notebook ฟรีที่ทำงานบนคลาวด์ของ Google** มี GPU ฟรีให้ใช้สำหรับเทรนโมเดล

> 🔑 **ทำไมต้องใช้ Colab?** เพราะการเทรนโมเดล Deep Learning ต้องใช้ **GPU** (การ์ดจอ) ซึ่งโน้ตบุ๊กส่วนใหญ่ไม่มี Colab เลยเป็นทางออกที่ดีที่สุดสำหรับนิสิต — ฟรี + ไม่ต้องลงอะไรเพิ่ม

- เข้า: [colab.research.google.com](https://colab.research.google.com)
- เปิดใช้งาน GPU: เมนู **Runtime → Change runtime type → Hardware accelerator → T4 GPU**

📺 **คลิปแนะนำ:** ค้นหา *"Google Colab tutorial for beginners"* บน YouTube — มีคลิปดีๆ จาก channel ของ [Google for Developers](https://www.youtube.com/@GoogleDevelopers)

### 2. บัญชี Roboflow (สำหรับ annotate รูปในบทที่ 6-7)

[Roboflow](https://roboflow.com) คือแพลตฟอร์ม annotate รูป + จัดการ dataset ที่นิยมในอุตสาหกรรม **มี free tier สำหรับโปรเจกต์ public**

- สมัครฟรี: [app.roboflow.com](https://app.roboflow.com)
- เลือกแผน **Public Plan (Free Forever)** — เหมาะกับการเรียนการสอน

📺 **คลิปแนะนำ:** ดู tutorial ชุด annotate รูปจาก [Roboflow YouTube channel](https://www.youtube.com/@Roboflow) (ค้น *"how to annotate images"*)

### 3. ความรู้ Python พื้นฐาน

ไม่ต้องเก่งมาก แค่อ่าน code ออกก็พอ ในคอร์สนี้เราจะ:

- เรียก library — `from ultralytics import YOLO`
- โหลดโมเดล — `model = YOLO('yolo11n')`
- เทรน — `model.train(...)`
- ประเมินผล — `model.val(...)`

ถ้ายังไม่คุ้นเลย แนะนำคลิปสั้น 1 ชั่วโมงนี้ก่อน:

📺 [freeCodeCamp YouTube channel](https://www.youtube.com/@freecodecamp) — ค้น *"Python for Beginners"* (มีคลิปยาว 1-4 ชม. ครอบคลุมพื้นฐานทั้งหมด)

---

## 🛠 ไฟล์ที่ใช้ในคอร์ส

ทุกไฟล์อยู่ในโฟลเดอร์ [`materials/`](../materials/) ของ repo นี้

| ไฟล์ | ใช้ในบท | คำอธิบาย |
|---|---|---|
| `Lab_YOLO.ipynb` | บท 4, 7 | Notebook หลักของแลป |
| `football.jpg`, `outlet.jpg` | บท 4 | รูปทดสอบ pre-trained YOLO |
| `Cat and Dog dataset.zip` | บท 6 | ตัวอย่าง raw dataset (รูปดิบ) |
| `Roboflow Cat and Dog.zip` | บท 6 | Dataset หลังผ่าน Roboflow แล้ว |
| `accident-dataset.zip` | บท 7 | Dataset สำหรับเทรน custom YOLO |

---

## 🤔 คำถามที่นิสิตมักถามตอนเริ่มต้น

<details>
<summary><b>Q1: ต้องเก่ง Math ขนาดไหน?</b></summary>

**ไม่จำเป็นต้องเก่ง** สำหรับคอร์สนี้ คุณแค่ต้องเข้าใจ **แนวคิดเชิงสัญชาตญาณ (intuition)** ว่าโมเดลทำงานยังไง ระดับ "ภาพและการเปรียบเทียบ" ก็พอ

ใน[บทที่ 5](05-how-yolo-learns.md) จะแตะเรื่องการเรียนรู้ของ neural network — ใช้ภาษาง่ายและตัวเลขประกอบ คุณไม่ต้องคำนวณอะไรเอง คณิตศาสตร์ระดับลึก (chain rule, derivative) เป็นแค่ optional reading ผ่านคลิป [3Blue1Brown](https://www.3blue1brown.com/topics/neural-networks) สำหรับคนที่อยากต่อยอด

</details>

<details>
<summary><b>Q2: GPU บน Colab ฟรีจริงเหรอ?</b></summary>

ฟรีจริง แต่มี **quota** กล่าวคือ ถ้าใช้นานเกินไปจะถูกตัด session และต้องรอกลับมาใหม่ภายหลัง สำหรับการเรียนการสอน 50-100 epochs บน dataset เล็ก (ไม่กี่ร้อยรูป) ใช้ฟรีก็พอ

ถ้าจะใช้งานจริงจังขึ้น แนะนำ **Colab Pro** (~$10/เดือน) จะได้ GPU แรงกว่าและ session ยาวกว่า

</details>

<details>
<summary><b>Q3: ทำไมต้อง YOLO ไม่ใช่โมเดลอื่น?</b></summary>

YOLO เป็นมาตรฐานของอุตสาหกรรมเพราะ:
- **เร็วมาก** — รันได้ real-time (>30 FPS) บน GPU ทั่วไป
- **แม่นยำ** — YOLO11x ทำ mAP@50-95 = 54.7 บน COCO ปัจจุบัน **เหนือกว่า Faster R-CNN รุ่น classic** ในแทบทุก benchmark
- **ใช้ง่าย** — Ultralytics ทำเป็น library ภาษา Python ที่เรียก 3 บรรทัดก็ใช้ได้
- **ชุมชนใหญ่** — ทุกปัญหาที่จะเจอ มีคนถามตอบไว้แล้วใน GitHub Issues

ในบทที่ 2-3 จะอธิบายให้ชัดเจนกว่านี้

</details>

---

## 🚀 พร้อมแล้ว? เริ่มกันเลย!

ถ้าสมัคร Google + Roboflow เรียบร้อยแล้ว ไปบทที่ 1 กันเลย

➡️ **[บทที่ 1 — AI, Computer Vision และ Object Detection คืออะไร](01-ai-cv-object-detection.md)**

---

| | |
|---|---|
| ⬅️ ก่อนหน้า | [README](../README.md) |
| ➡️ ถัดไป | [บทที่ 1 — AI, CV, Object Detection](01-ai-cv-object-detection.md) |
