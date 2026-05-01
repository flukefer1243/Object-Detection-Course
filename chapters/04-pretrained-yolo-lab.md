# บทที่ 4 — 🧪 Lab: ลองใช้ Pre-trained YOLO

> ⏱ เวลาประมาณ 20 นาที
> 🎯 **เป้าหมาย:** รัน Pre-trained YOLO11 บน Google Colab, ตรวจจับวัตถุในรูป, อ่านผลลัพธ์ (bounding boxes + class + confidence) ได้

---

## 4.1 เปิด Notebook ใน Colab

ในแลปนี้เราใช้ไฟล์ [`materials/Lab_YOLO.ipynb`](../materials/Lab_YOLO.ipynb) ที่อยู่ใน repo

### วิธีเปิด

**ตัวเลือก A — Upload เข้า Colab**
1. ดาวน์โหลด `Lab_YOLO.ipynb` จาก [`materials/`](../materials/)
2. เข้า [colab.research.google.com](https://colab.research.google.com)
3. **File → Upload notebook** → เลือกไฟล์

**ตัวเลือก B — เปิดตรงจาก GitHub** (ไม่ต้อง download)

1. ไปที่ [colab.research.google.com](https://colab.research.google.com) — ถ้ามี dialog "Open notebook" เปิดอัตโนมัติ ก็ไป step 2 เลย ถ้าไม่มี กด **File → Open notebook**
2. ใน dialog เลือกแท็บ **GitHub** (อยู่ระหว่าง "Recent" กับ "Drive")
3. ในช่อง search ใส่ URL ของ repo นี้: `https://github.com/<owner>/<repo>` (อาจารย์/ผู้สอนจะให้ URL จริง)
4. รอ 2-3 วินาทีให้ scan branches → เลือก branch `main`
5. ในรายการไฟล์ที่ขึ้นมา → คลิก `materials/Lab_YOLO.ipynb`
6. notebook จะเปิดในแท็บใหม่ — แต่ **ยังไม่ใช่ของคุณ** (read-only)
7. กด **File → Save a copy in Drive** เพื่อให้ Colab สร้าง copy ใน Google Drive ส่วนตัว → แก้ไข + รันได้

📺 **คลิปแนะนำ:** ค้น *"how to use Google Colab"* บน YouTube — channel แนะนำ: [Tech with Tim](https://www.youtube.com/@TechWithTim) หรือ [Google for Developers](https://www.youtube.com/@GoogleDevelopers)

### เปิด GPU runtime

ก่อนรันโค้ด — เปิด GPU ก่อน (เร็วกว่า CPU ~30 เท่า)

> **Runtime → Change runtime type → Hardware accelerator → T4 GPU → Save**

---

## 4.2 ติดตั้ง Ultralytics

YOLO11 ถูกแจกผ่าน **package `ultralytics`** บน pip

```python
!pip -q install ultralytics
```

> 💡 `!` เป็นเครื่องหมายของ Jupyter/Colab ที่บอกว่า "รันคำสั่งนี้ใน shell ไม่ใช่ Python" — เทียบเท่าการเปิด terminal แล้วพิมพ์ `pip install ultralytics`

> 📚 **Reference:** [Ultralytics — Quickstart](https://docs.ultralytics.com/quickstart/)

---

## 4.3 โหลดโมเดล Pre-trained

```python
from ultralytics import YOLO

model = YOLO('yolo11n')
```

🪄 **เกิดอะไรขึ้นในโค้ดนี้?**

1. `from ultralytics import YOLO` — import คลาส YOLO จาก library
2. `YOLO('yolo11n')` — โหลด **YOLO11 nano** ที่ pre-train บน COCO มาแล้ว
   - ครั้งแรกที่รัน Ultralytics จะดาวน์โหลดไฟล์ `yolo11n.pt` (~5 MB) อัตโนมัติ
3. ผลลัพธ์ — ได้ตัวแปร `model` ที่พร้อมใช้ inference ทันที

> 💡 **`'yolo11n'` vs `'yolo11n.pt'` — ต่างกันยังไง?**
> ทั้งสองใช้ได้เหมือนกัน — Ultralytics ฉลาดพอจะเข้าใจทั้งคู่:
> - `'yolo11n'` (ไม่มี `.pt`) → Ultralytics auto-resolve ว่า "หา weights `yolo11n.pt` มา download/load"
> - `'yolo11n.pt'` → ระบุไฟล์ตรงๆ
> - บทนี้ใช้แบบสั้น ส่วน[บทที่ 7](07-training-custom-yolo.md) จะใช้ `'yolo11n.pt'` ให้ชัดเจนเพราะ context การ fine-tune ต้องการ path ที่แน่นอน

### ทำไมต้อง `yolo11n`?

- `n` = nano เป็นรุ่นเล็กที่สุด เหมาะกับการเรียนเพราะ:
  - ดาวน์โหลดเร็ว (5 MB)
  - รันเร็วบน CPU
  - แม่นยำพอใช้กับงานทั่วไป

ถ้าอยากแม่นกว่า เปลี่ยนเป็น `'yolo11s'`, `'yolo11m'`, `'yolo11l'`, `'yolo11x'` ได้

---

## 4.4 รัน Inference บนรูปภาพ

ในโฟลเดอร์ [`materials/`](../materials/) เตรียม 2 รูปไว้ให้แล้ว: `football.jpg` และ `outlet.jpg`

> 📁 **ก่อนรัน — อัปโหลดรูปเข้า Colab:**
> 1. ดาวน์โหลด `football.jpg` และ `outlet.jpg` จาก folder `materials/` ของ repo มาเก็บใน computer ก่อน
> 2. ใน Colab — เปิด **Files panel** (ไอคอนโฟลเดอร์ทางซ้าย) → ลาก-วางไฟล์เข้าไป
> 3. ไฟล์จะอยู่ที่ `/content/football.jpg` และ `/content/outlet.jpg` ซึ่งเป็น **current working directory** เลยเรียกชื่อสั้นๆ ได้เลย
>
> ⚠️ **ข้อควรระวัง:** ไฟล์ใน Colab จะ**หายไปเมื่อ disconnect runtime** — ถ้าจะเก็บถาวร ใช้ Google Drive (จะสอนในบท 7)

```python
results = model(['football.jpg', 'outlet.jpg'])
```

📊 **Output ที่ได้:**

```
0: 640x640 10 persons, 1 sports ball, 35.1ms
1: 640x640 22 persons, 2 benchs, 1 handbag, 4 potted plants, 35.1ms
Speed: 16.9ms preprocess, 35.1ms inference, 172.7ms postprocess per image
```

โมเดล **ตรวจเจอ 10 คน + 1 ลูกบอล** ในรูปแรก, **22 คน + 2 ม้านั่ง + 1 กระเป๋า + 4 กระถาง** ในรูปที่สอง — ทั้งหมดในเวลา **35 มิลลิวินาที/ภาพ** (เร็วกว่ากระพริบตา!)

> 💡 **Note:** `model(...)` รองรับ:
> - Path ไฟล์: `'image.jpg'`
> - URL: `'https://...'`
> - List ของหลายรูป
> - NumPy array, PIL Image, video, webcam, ฯลฯ

---

## 4.5 อ่านผลลัพธ์ละเอียด

```python
for result in results:
    boxes = result.boxes

    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        print(f"Class: {model.names[cls]}, Conf: {conf:.2f}, Box: ({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")

    result.show()                       # แสดงผลในหน้าจอ (local เท่านั้น)
    result.save(filename="result.jpg")  # บันทึกลงไฟล์
```

> ⚠️ **`result.show()` บน Colab ไม่ทำงาน** — เพราะ Colab ไม่มี GUI display window ที่ PIL เปิดได้ ใช้ workaround นี้แทน:
>
> ```python
> import matplotlib.pyplot as plt
> for result in results:
>     plt.figure(figsize=(8, 6))
>     plt.imshow(result.plot()[:, :, ::-1])  # plot() คืนภาพ BGR (numpy) → สลับเป็น RGB
>     plt.axis('off')
>     plt.show()
> ```
>
> หรือถ้าแค่อยากดูไฟล์ที่ save ไว้ — ใช้ `from IPython.display import Image; Image('result.jpg')`

### โครงสร้างของ `box`

| Attribute | คำอธิบาย |
|---|---|
| `box.xyxy` | พิกัดมุมซ้ายบนและขวาล่าง `[x1, y1, x2, y2]` (pixel) |
| `box.xywh` | พิกัดจุดศูนย์กลาง + กว้าง×สูง `[xc, yc, w, h]` |
| `box.xyxyn` | เวอร์ชัน normalized (0-1) ของ xyxy — ค่าระหว่าง 0 ถึง 1 คือสัดส่วนต่อขนาดภาพ |
| `box.conf` | Confidence score (0-1) — โมเดลมั่นใจแค่ไหน |
| `box.cls` | Class ID (integer 0-79 สำหรับ COCO) |

> 💡 **ทำไมต้องเขียน `box.xyxy[0]` หรือ `box.conf[0]`?**
> Ultralytics เก็บค่าทุก attribute ใน **PyTorch tensor** (คล้าย array หลายมิติ) เพื่อรองรับ batch หลายๆ กล่องพร้อมกัน — ถึงแม้ box เดียวก็ตาม โครงสร้างยังเป็น `[[x1, y1, x2, y2]]` (ห่อ list อีกชั้น) ดังนั้น `[0]` คือ "ดึงค่าแถวแรก (เพราะมีแถวเดียว)" ออกมาเพื่อ unpack เป็นตัวเลข 4 ค่า

### `model.names` — แผนที่จาก ID → ชื่อ class

```python
model.names[0]   # 'person'
model.names[16]  # 'cat'
model.names[17]  # 'dog'
```

> 📚 **Reference:** [Ultralytics — Predict mode](https://docs.ultralytics.com/modes/predict/) | [Box object reference](https://docs.ultralytics.com/reference/engine/results/#ultralytics.engine.results.Boxes)

---

## 4.6 นับวัตถุแต่ละ class

```python
from collections import Counter

# วัตถุที่เจอในรูปแรก
objects = results[0]

class_ids = [int(box.cls[0]) for box in objects.boxes]
counts = Counter(class_ids)

for cls_id, count in counts.items():
    print(f"{model.names[cls_id]}: {count}")
```

📊 **Output:**

```
person: 10
sports ball: 1
```

ตรงกับที่ Ultralytics บอกเป๊ะ — **10 person + 1 sports ball**

---

## 4.7 ลองด้วยรูปของตัวเอง

อัปโหลดรูปของคุณเองเข้า Colab แล้วลองใหม่

```python
from google.colab import files
uploaded = files.upload()  # เปิด dialog เลือกไฟล์

# ใช้ชื่อไฟล์ที่ upload มา
fname = list(uploaded.keys())[0]
results = model(fname)

results[0].show()
```

### ✏️ ความท้าทาย — ลองทำเอง

1. ลองรูปที่มีคน 1 คน + หมา 1 ตัว → โมเดลตรวจเจอครบไหม?
2. ลองรูปที่มีของในเงามืด หรือถ่ายไกลมากๆ → confidence ลดลงไหม?
3. ลองรูปที่มี class ที่ **ไม่มีใน COCO** เช่น "ไอศกรีม" → จะเกิดอะไรขึ้น?

---

## 4.8 เคล็ดลับและข้อควรระวัง

<details>
<summary><b>Q: ทำไมตรวจไม่เจอวัตถุที่ฉันเห็นชัดๆ?</b></summary>

โมเดล **ฉลาดเฉพาะ 80 class ที่ COCO รู้จักเท่านั้น** ถ้ามีวัตถุนอก list (เช่น แมลง, อุปกรณ์เฉพาะ, ป้ายภาษาไทย) — โมเดลจะตรวจไม่เจอ

วิธีแก้: **Fine-tune YOLO ด้วย dataset ของตัวเอง** (บทที่ 6-7)

</details>

<details>
<summary><b>Q: ปรับความเข้มงวด (threshold) ได้ไหม?</b></summary>

ได้ ส่ง argument `conf=` ตอน predict

```python
results = model('image.jpg', conf=0.5)  # เก็บเฉพาะที่ confidence ≥ 0.5
results = model('image.jpg', conf=0.1)  # เอาทุกอย่างที่โมเดลเดาได้
```

ค่า default คือ `conf=0.25`

</details>

<details>
<summary><b>Q: รันบน video / webcam ได้ไหม?</b></summary>

ได้

```python
results = model('video.mp4', save=True)  # บันทึก video ที่มี bbox วาดทับ
results = model(0)                        # 0 = webcam แรก (ใน local — Colab ไม่มี cam)
```

</details>

<details>
<summary><b>Q: รันบนกล้องสด ๆ ได้ไหม?</b></summary>

ได้บน local computer (Colab ไม่มี webcam)

```python
results = model(source=0, show=True, stream=True)
for r in results:
    pass  # process ผลลัพธ์ frame ต่อ frame
```

</details>

---

## 🎓 สรุปบทนี้ (TL;DR)

```python
# YOLO ทั้งหมดในแค่ 4 บรรทัด!
from ultralytics import YOLO
model = YOLO('yolo11n')
results = model('image.jpg')
results[0].show()
```

1. **Pre-trained YOLO** ใช้ได้ทันทีใน 4 บรรทัด — ไม่ต้องเทรน
2. โมเดล nano (5 MB) เร็วพอบน CPU, แม่นยำพอสำหรับ 80 classes ของ COCO
3. ผลลัพธ์ = list ของ `Results` ที่มี `boxes` พร้อมพิกัด, confidence, class
4. ปรับ `conf=` เพื่อกรอง detection ที่อ่อนได้
5. **ข้อจำกัด:** รู้จักเฉพาะ 80 classes ของ COCO → ถ้าจะตรวจอย่างอื่นต้อง **fine-tune** เอง

---

## 📚 อ่านต่อ

- 📚 [Ultralytics — Predict mode docs](https://docs.ultralytics.com/modes/predict/) — argument ทั้งหมดของ `model()`
- 📚 [Ultralytics — Results API](https://docs.ultralytics.com/modes/predict/#working-with-results) — วิธีดึงข้อมูลจาก `results`
- 📺 [Ultralytics tutorials playlist](https://www.youtube.com/@Ultralytics)
- 📚 [Roboflow — YOLO11 Tutorial](https://blog.roboflow.com/yolov11-how-to-train-custom-data/)

---

| | |
|---|---|
| ⬅️ ก่อนหน้า | [บทที่ 3 — รู้จัก YOLO](03-yolo-overview.md) |
| ➡️ ถัดไป | [บทที่ 5 — Neural Network และ YOLO เรียนรู้ได้อย่างไร](05-how-yolo-learns.md) |
