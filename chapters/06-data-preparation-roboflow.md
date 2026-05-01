# บทที่ 6 — เตรียมข้อมูลสำหรับ YOLO ด้วย Roboflow

> ⏱ เวลาประมาณ 25 นาที
> 🎯 **เป้าหมาย:** เข้าใจขั้นตอนการเตรียม dataset, ใช้ Roboflow annotate รูป + export เป็น YOLO format, เข้าใจ data.yaml และ label format

---

## 6.1 ทำไมการเตรียมข้อมูลถึงสำคัญที่สุด?

> **"Garbage in, garbage out"** — ถ้าข้อมูลห่วย โมเดลก็ห่วย ไม่ว่าจะ tune hyperparameter ดียังไง

ในงานวิจัย CV จริง **80% ของเวลา** หมดไปกับการเตรียมข้อมูล ไม่ใช่การเทรนโมเดล

---

## 6.2 ขั้นตอนการเตรียมข้อมูล (Data Preparation)

![Data preparation steps](images/slide-15.png)

```mermaid
flowchart LR
    A["<b>1. Collect Images</b><br/>• ถ่ายเอง<br/>• ดาวน์โหลด<br/>• สแครป web<br/>• Sensor / camera"]
    B["<b>2. Annotate</b><br/>• roboflow.com<br/>• LabelImg<br/>• LabelMe / CVAT"]
    C["<b>3. Generate Dataset</b><br/>• Split train/val/test<br/>• Augmentation<br/>• Export"]
    A --> B --> C
```

### 1. Collect Images — เก็บรูป

> **กฎทอง: "Variety" — ความหลากหลาย**

- 📐 **มุมกล้อง** — ใกล้ ไกล สูง ต่ำ
- 💡 **แสง** — กลางวัน กลางคืน ในร่ม กลางแจ้ง
- 🎨 **พื้นหลัง** — บ้าน สนาม ถนน ห้อง
- 📏 **ขนาดวัตถุ** — เต็มเฟรม จุดเล็กๆ
- 🌧 **สภาพอากาศ** (สำหรับงานนอก) — ฝน ฟ้าใส หมอก

> 💡 **Rule of thumb (ขนาด dataset):**
> - **Workshop / ห้องเรียน:** ขั้นต่ำ ~50 รูป/class, ดีพอใช้ ~150-200 รูป/class
> - **Production:** Ultralytics official tip แนะนำ **≥1500 รูป/class** ([Ultralytics — Tips for Best Training Results](https://docs.ultralytics.com/yolov5/tutorials/tips_for_best_training_results/))
> - คอร์สนี้ใช้ขนาด workshop เพื่อให้เทรนได้ทันใน 1 ชั่วโมง — ในงานจริงต้องเก็บข้อมูลเพิ่ม

### 2. Annotate — บอกโมเดลว่า "ของอยู่ตรงไหน"

ใช้ tool ต่อไปนี้:

| Tool | ฟรี? | จุดเด่น | ลิงก์ |
|---|---|---|---|
| **Roboflow** ⭐ | ฟรี (public) | Web-based, AI auto-label, export YOLO ได้ทันที | [roboflow.com](https://roboflow.com) |
| **LabelImg** | ฟรี | Desktop, รองรับ YOLO format | [github.com/HumanSignal/labelImg](https://github.com/HumanSignal/labelImg) |
| **LabelMe** | ฟรี | Polygon labeling | [github.com/wkentaro/labelme](https://github.com/wkentaro/labelme) |
| **CVAT** | ฟรี (open source) | Video, frame interpolation | [cvat.ai](https://www.cvat.ai/) |

> 📚 **Comparison:** [Roboflow blog — Best Annotation Platforms 2025](https://blog.roboflow.com/data-annotation-platforms/)

ในคอร์สนี้เราใช้ **Roboflow** เพราะใช้งานง่ายและรองรับ YOLO format โดยตรง

### 3. Generate Dataset — แบ่ง + Augment + Export

- **Split** → แบ่งข้อมูลเป็น 3 ส่วน: Train / Validation / Test (จะอธิบายในส่วน 6.5)
- **Augmentation** (เลือกได้) → เพิ่มความหลากหลายของข้อมูลโดยไม่ต้องเก็บรูปเพิ่ม
- **Export** → ดาวน์โหลดในรูปแบบที่ YOLO อ่านได้

---

## 6.3 รู้จัก Roboflow

![Roboflow](images/slide-16.png)

[Roboflow](https://roboflow.com) เป็นแพลตฟอร์ม end-to-end สำหรับ Computer Vision ที่ใช้กันในอุตสาหกรรม

### Roboflow ทำอะไรได้บ้าง?

- 🏷 **Annotate รูป** ผ่าน web (มี AI auto-label ด้วย SAM-2)
- 🗂 **จัดการ dataset** เก็บ version ทุกครั้งที่แก้ไข
- 🔄 **แปลง format** ระหว่าง YOLO / COCO / Pascal VOC / TFRecord (>30 รูปแบบ)
- ⚡ **Augmentation อัตโนมัติ** — flip, rotate, blur, crop, ฯลฯ
- 🌐 **Roboflow Universe** — public dataset > 200K ชุด ใช้ฟรี
- 🚀 **Hosted training + deployment** (paid tier)

### ราคา

- **Public Plan (Free Forever)** — ใช้ฟรีถ้าโปรเจกต์เป็น public
- **Premium** — สำหรับโปรเจกต์ private + ทีมใหญ่

> 📚 **Reference:** [Roboflow docs](https://docs.roboflow.com/) | ข้อมูลผู้ใช้ 1M+ developers, 16K+ องค์กร

📺 **คลิปแนะนำ:** [Roboflow YouTube channel](https://www.youtube.com/@Roboflow) — มี playlist *"Getting Started"* และ *"How to Label Images"* ให้ดู

---

## 6.4 ตั้งค่า Workspace ใน Roboflow ครั้งแรก

![Roboflow setup](images/slide-17.png)

### ขั้นตอนการสมัคร

1. ไปที่ [app.roboflow.com](https://app.roboflow.com) → Sign up ด้วย Google
2. เมื่อเข้าครั้งแรกเลือก **Create my own workspace**
3. ตั้งชื่อ workspace เช่น `yolo-lab`
4. **เลือกแผน Public Plan (Free Forever)** ⬅️ สำคัญ! สำหรับงานเรียน
5. กด **Continue**

![Roboflow invite team](images/slide-18.png)

6. หน้าเชิญทีม — สามารถข้ามได้ (กด **Create Workspace** ที่ปุ่มล่าง)

### สร้าง Project ใหม่

![Roboflow new project](images/slide-19.png)

7. หน้า Projects — กด **+ New Project**
8. กรอกข้อมูล:
   - **Project Name** — ชื่อโปรเจกต์ เช่น `cat-dog-detector`
   - **Annotation Group** — ชื่อกลุ่ม class เช่น `pets`
   - **Project Type** — เลือก **Object Detection**
   - **License** — `CC BY 4.0` (สำหรับ public)
9. กด **Create Public Project**

### Upload + Annotate

10. ลาก-วางรูปเข้า → กด **Save and Continue**
11. ไปที่ tab **Annotate** → คลิกที่รูปเพื่อ annotate
12. ใช้ **Bounding Box tool** ลากกล่องล้อมวัตถุ → เลือก class
13. ทำซ้ำกับรูปทุกใบ

> 💡 **เคล็ดลับ:** Roboflow มี **Smart Polygon** + **Auto-label** ที่ใช้ SAM-2 ช่วยทำ annotation อัตโนมัติ — ลองใช้ดูช่วยลดเวลา 70%+

### Generate Version + Export

14. ไปที่ tab **Generate** → ตั้งค่า preprocessing + augmentation
15. กด **Generate** สร้าง version ของ dataset
16. ที่ tab **Versions** → กด **Download Dataset** → เลือก format **YOLO11** หรือ **YOLOv8** → กด **Continue** → **Show download code**
17. ได้ snippet code ที่ใช้ใน Colab ได้เลย

```python
from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("yolo-lab").project("cat-dog-detector")
version = project.version(1)
dataset = version.download("yolov11")
```

> 🔑 **`YOUR_API_KEY` หาที่ไหน?**
> 1. Login Roboflow → คลิกชื่อ workspace ด้านซ้ายบน
> 2. **Settings → API Keys**
> 3. คัดลอก **Private API Key** ของคุณ (ถ้ายังไม่มีให้ "Generate new key")
> 4. ⚠️ **ห้ามเอาไป commit ขึ้น public GitHub** — ใช้ Colab Secrets แทนถ้าจะแชร์ notebook
>
> 💡 **Tip:** ใน notebook downloaded จาก Roboflow → snippet จะใส่ key อัตโนมัติให้แล้ว ไม่ต้องคัดลอกเอง

---

## 6.5 Train / Validation / Test split

```mermaid
flowchart TD
    D["<b>Dataset ทั้งหมด</b><br/>(เช่น 1,000 รูป)"]
    D --> T["<b>Train</b> (~70-80%)<br/>สอนโมเดล<br/>ปรับ weights"]
    D --> V["<b>Validation</b> (~10-15%)<br/>ตรวจระหว่างเทรน<br/>tune hyperparameter"]
    D --> Te["<b>Test</b> (~10-15%)<br/>สอบสุดท้าย 'ปิดตา'<br/>ห้ามเห็นตอนเทรน"]
    style T fill:#dbeafe,stroke:#3b82f6,color:#000
    style V fill:#fef3c7,stroke:#f59e0b,color:#000
    style Te fill:#fecaca,stroke:#ef4444,color:#000
```

| ส่วน | สัดส่วน | หน้าที่ |
|---|---|---|
| **Train** | 70-80% | ใช้สอนโมเดล (ปรับ weights) |
| **Validation** | 10-15% | ใช้เช็ก performance ระหว่างเทรน → tune hyperparameter |
| **Test** | 10-15% | ใช้สอบโมเดลครั้งสุดท้าย — โมเดลห้ามเห็นเด็ดขาด! |

> 📐 **สัดส่วนต้องรวม = 100%** — สูตรที่นิยม: **80/10/10**, **70/15/15**, **70/20/10** (ตัวเลขในตารางเป็นช่วงเพื่อให้ flex ได้ — ไม่ใช่ให้รวมเกิน 100%)

> ⚠️ **กฎเหล็ก:** test set ต้อง **ไม่เคยถูกใช้ตอนเทรน** เลย — ไม่งั้นผลที่ได้จะ "ดีปลอม" (data leakage)

> 📚 **Reference:** [Andrew Ng — Train/Dev/Test sets (DeepLearning.AI)](https://www.deeplearning.ai/) | [Roboflow blog](https://blog.roboflow.com/train-test-split/)

---

## 6.6 โครงสร้างของ YOLO dataset

![YOLO dataset structure](images/slide-20.png)

หลังจาก export จาก Roboflow คุณจะได้โฟลเดอร์ในรูปแบบนี้

```
dataset/
├── data.yaml
├── train/
│   ├── images/
│   │   ├── img001.jpg
│   │   ├── img002.jpg
│   │   └── ...
│   └── labels/
│       ├── img001.txt
│       ├── img002.txt
│       └── ...
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

| ไฟล์/โฟลเดอร์ | คำอธิบาย |
|---|---|
| `data.yaml` | ไฟล์ config หลัก (path + names ของ class) |
| `train/images/` | รูป train (.jpg/.png) |
| `train/labels/` | annotation ของรูป train (.txt) |
| `valid/`, `test/` | โครงสร้างเดียวกับ train |

**กฎการตั้งชื่อสำคัญ:**
- ไฟล์ label `.txt` ต้องชื่อ**เหมือนรูปทุกอย่าง** ยกเว้นนามสกุล
- `images/img001.jpg` ↔ `labels/img001.txt`

### ไฟล์ data.yaml

```yaml
train: ../train/images
val: ../valid/images
test: ../test/images

nc: 3                              # number of classes
names: ['accident', 'car', 'fire'] # ชื่อ class ตามลำดับ index

roboflow:
  workspace: yololab-ivkrm
  project: accident-demo-zelbw
  version: 1
  license: CC BY 4.0
  url: https://universe.roboflow.com/yololab-ivkrm/...
```

| Key | คำอธิบาย |
|---|---|
| `train` / `val` / `test` | path ไปยังโฟลเดอร์ images |
| `nc` | จำนวน class ทั้งหมด |
| `names` | ชื่อแต่ละ class — index 0 ตรงกับ class_id 0 ในไฟล์ label |

> 📚 **Reference:** [Ultralytics — Detection datasets](https://docs.ultralytics.com/datasets/detect/)

---

## 6.7 รูปแบบไฟล์ Label ของ YOLO

![Label format](images/slide-21.png)

แต่ละรูปจะมีไฟล์ `.txt` คู่กัน — **1 บรรทัด = 1 วัตถุ**

```
<class_id> <x_center> <y_center> <width> <height>
```

### ตัวอย่างไฟล์ `images_153-2_jpg.rf.ff4d3ecbd06c3bdc4f342ae78cf5c69b3.txt`

```
2 0.65234375 0.615625 0.58671875 0.72578125
```

แปลว่า:
- **class_id = 2** ← เลขนี้ต้องไปดูใน `data.yaml` ตัวอย่างใน §6.6 ที่ระบุ `names: ['accident', 'car', 'fire']` ดังนั้น **class_id 2 = fire** (index เริ่มจาก 0: 0=accident, 1=car, 2=fire)
- **x_center = 0.652** (ของความกว้างภาพ)
- **y_center = 0.616** (ของความสูงภาพ)
- **width = 0.587** (ของความกว้างภาพ)
- **height = 0.726** (ของความสูงภาพ)

### กฎสำคัญ

> ⚠️ **ค่าทุกตัวต้อง normalize ให้อยู่ในช่วง [0, 1]**
> - x, w → หารด้วยความกว้างภาพ
> - y, h → หารด้วยความสูงภาพ

> ⚠️ **`class_id` เริ่มจาก 0** ไม่ใช่ 1

### แปลงจาก pixel → normalized

ตัวอย่าง — รูปขนาด **1024×768 pixel**, Bounding box pixel: `x1=200, y1=150, x2=600, y2=550`

**Step 1 — หา center และขนาดเป็น pixel:**

```
x_center_pixel = (200 + 600) / 2 = 400
y_center_pixel = (150 + 550) / 2 = 350
w_pixel        = 600 - 200       = 400
h_pixel        = 550 - 150       = 400
```

**Step 2 — normalize หารด้วยขนาดภาพ:**

```
x_center = 400 / 1024 = 0.391
y_center = 350 / 768  = 0.456
w        = 400 / 1024 = 0.391
h        = 400 / 768  = 0.521
```

**Step 3 — เขียนลงไฟล์ label** (สมมติ class_id = 0):

```
0 0.391 0.456 0.391 0.521
```

> 💡 **ข่าวดี:** Roboflow ทำขั้นตอนนี้ให้อัตโนมัติ — คุณแค่ลาก bbox เป็น pixel มันแปลงให้

---

## 6.8 ตัวอย่าง dataset ใน repo

ในโฟลเดอร์ [`materials/`](../materials/) มี 3 ไฟล์ dataset

| ไฟล์ | คำอธิบาย |
|---|---|
| `Cat and Dog dataset.zip` | Raw dataset — รูปดิบที่ยังไม่ annotate (ใช้ฝึก annotate ใน Roboflow) |
| `Roboflow Cat and Dog.zip` | Same dataset แต่ annotate + export จาก Roboflow แล้ว |
| `accident-dataset.zip` | Dataset สำเร็จรูปสำหรับใช้ในแลปบทที่ 7 (3 class: accident, car, fire) |

ลอง unzip ตรวจ structure เปรียบเทียบกับ section 6.6 ดู

---

## 6.9 Augmentation — เพิ่มข้อมูลโดยไม่ต้องเก็บเพิ่ม

![Augmentation](images/slide-30.png)

**Augmentation** = การ "บิดเบือน" ข้อมูลเดิมเพื่อให้โมเดลเห็นความหลากหลายมากขึ้น

### เทคนิคที่ใช้บ่อย

| เทคนิค | ทำอะไร | เมื่อไรใช้ |
|---|---|---|
| **Horizontal flip** | กลับซ้าย-ขวา | งานทั่วไป |
| **Rotation** | หมุน ±15° | กล้องที่อาจเอียง |
| **Translation** | เลื่อน X/Y | วัตถุไม่อยู่กลางเสมอ |
| **Scale** | ย่อ/ขยาย | วัตถุมีหลายขนาด |
| **HSV jitter** | ปรับ hue/sat/value | งานในแสงที่เปลี่ยน |
| **Mosaic** ⭐ YOLO | ต่อ 4 รูปเป็น 1 รูป | YOLO default — ช่วยมาก |
| **MixUp** | blend 2 รูป | งาน classification |

### Default ของ Ultralytics YOLO

```yaml
mosaic: 1.0      # ทำ mosaic ทุกครั้ง
fliplr: 0.5      # กลับซ้าย-ขวา 50% ของเวลา
flipud: 0.0      # ไม่ flip บน-ล่าง
hsv_h: 0.015     # hue jitter
hsv_s: 0.7       # saturation jitter  
hsv_v: 0.4       # brightness jitter
degrees: 0.0     # ไม่หมุน
translate: 0.1   # เลื่อนได้ 10%
scale: 0.5       # ย่อ-ขยาย 50%
```

> ⚙️ Mosaic จะถูกปิดอัตโนมัติใน **10 epochs สุดท้าย** (`close_mosaic=10`) เพื่อให้โมเดล converge บนข้อมูลปกติ

> 📚 **Reference:** [Ultralytics — Data Augmentation](https://docs.ultralytics.com/guides/yolo-data-augmentation/)

📺 **คลิปแนะนำ:** ค้น *"image augmentation explained"* บน YouTube — [Roboflow channel](https://www.youtube.com/@Roboflow) มี content ดีๆ

---

## 🎓 สรุปบทนี้ (TL;DR)

1. **80% ของเวลา = เตรียมข้อมูล** — ทุ่มเทกับขั้นนี้คุ้มที่สุด
2. ขั้นตอน: **Collect → Annotate → Split → Augment → Export**
3. ใช้ **Roboflow** ทำได้หมดในที่เดียว — ฟรีสำหรับ public project
4. แบ่งข้อมูลเป็น **Train (70-80%) / Val (10-20%) / Test (10-15%)**
5. **YOLO label format:** `<class_id> <x_center> <y_center> <width> <height>` — normalize [0,1], class เริ่มจาก 0
6. **data.yaml** บอก path ของแต่ละ split + ชื่อ class
7. **Augmentation** เพิ่มความหลากหลายของข้อมูลแบบไม่ต้องเก็บเพิ่ม

---

## 📚 อ่านต่อ

- 📚 [Ultralytics — Detection datasets](https://docs.ultralytics.com/datasets/detect/)
- 📚 [Roboflow docs — Quickstart](https://docs.roboflow.com/quickstart)
- 📚 [Roboflow Universe](https://universe.roboflow.com/) — ดาวน์โหลด public dataset
- 📺 [Roboflow YouTube Channel](https://www.youtube.com/@Roboflow)
- 📚 *Best Practices for Data Annotation* — [Roboflow blog](https://blog.roboflow.com/tips-for-how-to-label-images/)

---

| | |
|---|---|
| ⬅️ ก่อนหน้า | [บทที่ 5 — Neural Network และ YOLO เรียนรู้](05-how-yolo-learns.md) |
| ➡️ ถัดไป | [บทที่ 7 — 🧪 Lab: ฝึกฝน YOLO ด้วยชุดข้อมูลของตัวเอง](07-training-custom-yolo.md) |
