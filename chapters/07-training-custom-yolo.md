# บทที่ 7 — 🧪 Lab: ฝึกฝน YOLO ด้วยชุดข้อมูลของตัวเอง

> ⏱ เวลาประมาณ 30 นาที
> 🎯 **เป้าหมาย:** เทรน YOLO11 บน custom dataset (accident-dataset), validate, และทดสอบ inference บนรูปใหม่

---

## 7.1 ภาพรวมของแลปนี้

ในแลปนี้เราจะเทรน YOLO11n ให้ตรวจจับ 3 class:
- **accident** — อุบัติเหตุรถยนต์
- **car** — รถยนต์
- **fire** — ไฟไหม้

ใช้ dataset ใน [`materials/accident-dataset.zip`](../materials/accident-dataset.zip) ที่ annotate มาให้แล้ว

📓 **ใช้ notebook เดียวกับบทที่ 4:** [`materials/Lab_YOLO.ipynb`](../materials/Lab_YOLO.ipynb) — ส่วนล่างของไฟล์เป็น training section

📺 **คลิปแนะนำ:** ค้น *"train YOLO11 custom dataset"* บน YouTube — channel แนะนำ: [Ultralytics](https://www.youtube.com/@Ultralytics) และ [Roboflow](https://www.youtube.com/@Roboflow)

---

## 7.2 เตรียม dataset บน Google Drive

เพื่อความสะดวก เราจะ upload dataset ขึ้น Google Drive ก่อน แล้วให้ Colab mount เข้ามาใช้

### ขั้นตอน

1. ดาวน์โหลด `accident-dataset.zip` จาก [`materials/`](../materials/)
2. ไปที่ [drive.google.com](https://drive.google.com)
3. สร้าง folder ชื่อ `Shared Files For Workshop/YOLO/`
4. Upload `accident-dataset.zip` เข้าไปในโฟลเดอร์

> 💡 **ทางเลือก:** ถ้าไม่อยากผ่าน Drive — upload ไฟล์ตรงเข้า Colab ได้ (`Files panel → upload`) แต่ทุกครั้งที่ disconnect runtime จะหายไป Drive จะถาวรกว่า

---

## 7.3 Mount Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

🪄 จะมี popup ขอ permission — กดอนุญาตให้ Colab เข้าถึง Drive

หลังจากนั้นไฟล์ใน Drive จะอยู่ที่ `/content/drive/MyDrive/...`

---

## 7.4 Unzip dataset

```python
!unzip -q "/content/drive/MyDrive/Shared Files For Workshop/YOLO/accident-dataset.zip"
```

> 💡 `-q` = quiet mode (ไม่ print ทุกไฟล์ที่ extract)

หลัง unzip จะได้โฟลเดอร์ `/content/accident-dataset/` ที่มีโครงสร้างตามบทที่ 6.6

---

## 7.5 ตั้งค่า path

```python
DATASET_DIR = "/content/accident-dataset"
RUNS_DIR    = "/content/runs"

data_yaml = f"{DATASET_DIR}/data.yaml"

print("✅ Dataset directory:", DATASET_DIR)
print("✅ Training runs will be saved to:", RUNS_DIR)
print("✅ Dataset config file:", data_yaml)
```

| ตัวแปร | ความหมาย |
|---|---|
| `DATASET_DIR` | path ของ dataset ที่ unzip แล้ว |
| `RUNS_DIR` | path ที่ Ultralytics จะเก็บ checkpoints + logs |
| `data_yaml` | path ของไฟล์ config ที่ YOLO จะอ่าน (ดูบทที่ 6.6) |

---

## 7.6 ตรวจสอบ GPU

```python
import torch, sys, platform
print(f"Python: {sys.version.split()[0]} | Torch: {torch.__version__}")
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("⚠️ Enable GPU: Runtime → Change runtime type → GPU")
```

ผลลัพธ์ที่ต้องการ

```
Python: 3.12.11 | Torch: 2.8.0+cu126
CUDA available: True
GPU: Tesla T4
```

> ⚠️ ถ้าได้ `CUDA available: False` → Runtime → Change runtime type → **T4 GPU**

---

## 7.7 เทรนโมเดล

```python
import torch, ultralytics, time
from ultralytics import YOLO

print("Ultralytics:", ultralytics.__version__)
device = 0 if torch.cuda.is_available() else "cpu"
print("Using device:", device)
```

### Concept ใหม่ที่ต้องรู้ก่อนรันโค้ด

ก่อนเรียก `model.train()` มาทำความเข้าใจ 3 concept ที่จะใช้

**1. Transfer learning (Fine-tuning)** ⭐
- แทนที่จะเทรนจาก scratch — เริ่มจาก `yolo11n.pt` ที่ Ultralytics ฝึกบน COCO มาให้แล้ว
- ปรับ weights ให้เข้ากับ class ใหม่ (accident, car, fire) ใช้ข้อมูลน้อยกว่ามาก เทรนเร็วกว่ามาก
- 📚 [Ultralytics — Transfer learning](https://docs.ultralytics.com/yolov5/tutorials/transfer_learning_with_frozen_layers/)

**2. Optimizer**
- **SGD** (Stochastic Gradient Descent) — classic, ต้อง tune lr ให้ดี
- **AdamW** — adaptive, ทำงานได้ดีโดยไม่ต้อง tune มาก เหมาะกับ dataset เล็ก
- **`auto`** ⭐ — Ultralytics จะเลือก SGD/AdamW + lr ที่เหมาะสมเองตามขนาด dataset (แนะนำ)
- 📺 ค้น *"deep learning optimizers explained"* บน YouTube — [sentdex channel](https://www.youtube.com/@sentdex)

**3. Early stopping (`patience`)**
- ถ้า validation metric ไม่ดีขึ้น `patience` epochs ติดต่อกัน → หยุดเทรนเลย — ประหยัดเวลา + ป้องกัน overfit (จะเรียนใน[บทที่ 9](09-improve-model.md))

### โค้ด train

```python
MODEL   = "yolo11n.pt"   # เริ่มจาก pre-trained nano
EPOCHS  = 50
IMGSZ   = 640
BATCH   = 8

PROJECT = RUNS_DIR
RUN     = "train"

model = YOLO(MODEL)

results = model.train(
    data=data_yaml,
    epochs=EPOCHS,
    imgsz=IMGSZ,
    batch=BATCH,
    device=device,
    project=PROJECT,
    name=RUN,
    optimizer="auto",   # Ultralytics เลือก SGD/AdamW + lr ที่เหมาะสมเอง
    patience=20,
    seed=42,            # reproducibility — รันใหม่ได้ผลเหมือนเดิม
)

print("✅ Training complete. Best weights at:")
print(f"{PROJECT}/{RUN}/weights/best.pt")
```

### พารามิเตอร์ที่สำคัญ

| Parameter | ความหมาย | Default | คำแนะนำ |
|---|---|---|---|
| `data` | path ของ data.yaml | — | **บังคับ** |
| `epochs` | จำนวนรอบเทรน | 100 | 50-300 ขึ้นกับ dataset |
| `imgsz` | ขนาดรูป (สี่เหลี่ยมจัตุรัส) | 640 | 640 = ค่าทั่วไป |
| `batch` | ขนาด batch | 16 | 8-32 ขึ้นกับ GPU memory |
| `device` | GPU index หรือ `"cpu"` | auto | `0` = GPU แรก |
| `optimizer` | algorithm ปรับ weights | `'auto'` | ใช้ `'auto'` ปลอดภัยสุด |
| `patience` | epochs ที่ทนรอถ้า val ไม่ดีขึ้น | 100 | 20-30 สำหรับ dataset เล็ก |
| `lr0` | learning rate เริ่มต้น | 0.01 (SGD) / 0.001 (Adam auto) | ปกติไม่ต้องแตะถ้าใช้ `optimizer='auto'` |
| `seed` | random seed | None | ใส่เพื่อ reproducibility |

> ⚠️ **ระวัง:** ถ้าจะ override เป็น `optimizer="Adam"` หรือ `"AdamW"` ด้วยตนเอง — ต้องตั้ง `lr0=0.001` (ไม่ใช่ 0.01) มิฉะนั้น loss จะ **diverge** หรือ NaN

> 📚 **Full list:** [Ultralytics — Train mode](https://docs.ultralytics.com/modes/train/) | [Configuration](https://docs.ultralytics.com/usage/cfg/)

### สิ่งที่จะเห็นระหว่างเทรน

```
Epoch    GPU_mem   box_loss  cls_loss  dfl_loss  Instances  Size
1/50     2.34G     1.234     2.456     1.123     27         640: 100%|████| 22/22 [00:14<00:00]
                Class    Images  Instances  Box(P    R    mAP50  mAP50-95)
                  all      40        58     0.34   0.42  0.31    0.13

Epoch    GPU_mem   box_loss  cls_loss  dfl_loss  Instances  Size
2/50     2.34G     1.156     2.234     1.098     31         640: 100%|████| 22/22 [00:13<00:00]
                Class    Images  Instances  Box(P    R    mAP50  mAP50-95)
                  all      40        58     0.41   0.48  0.39    0.18

...

Epoch    GPU_mem   box_loss  cls_loss  dfl_loss  Instances  Size
50/50    2.34G     0.523     0.612     0.445     30         640: 100%|████| 22/22 [00:13<00:00]
```

ตัวเลขที่ต้องสังเกต

- **box_loss** — error ของตำแหน่งกล่อง → ลดลงเรื่อยๆ
- **cls_loss** — error ของ classification → ลดลงเรื่อยๆ
- **mAP50** — mean Average Precision ที่ IoU=0.5 → เพิ่มขึ้นเรื่อยๆ (จะอธิบายใน[บทที่ 8](08-evaluation-metrics.md))
- **mAP50-95** — เข้มงวดกว่า → เพิ่มขึ้นเรื่อยๆ

#### benchmark — ค่า mAP เท่าไรถึงเรียกว่า "ดี"?

| mAP@50 | คุณภาพโดยประมาณ (สำหรับ custom dataset เล็ก) |
|---|---|
| < 0.30 | ❌ ต่ำมาก — ต้องตรวจ data + labels ก่อน tune อะไร |
| 0.30 – 0.60 | 🟡 พอใช้ — ยังมี room ปรับปรุง (ดู[บทที่ 9](09-improve-model.md)) |
| 0.60 – 0.85 | ✅ ดี — เริ่ม deploy ได้ |
| > 0.85 | ⭐ ดีมาก — แต่ระวัง **overfit** ถ้า dataset เล็ก |

> 📊 **เปรียบเทียบ:** Pre-trained YOLO11n บน COCO ได้ mAP@50-95 = 39.5 — แต่ COCO มี 80 classes + 118K รูป ดังนั้นเปรียบโดยตรงกับ custom dataset 3 class ไม่ได้

⏱ **เวลาที่ใช้:** ~15-20 นาที บน T4 GPU สำหรับ 50 epochs + dataset เล็ก

### ผลลัพธ์ที่ได้หลังเทรนเสร็จ

```
runs/train/
├── weights/
│   ├── best.pt
│   └── last.pt
├── args.yaml
├── results.csv
├── results.png
├── confusion_matrix.png
├── F1_curve.png
├── PR_curve.png
├── train_batch0.jpg
└── val_batch0_pred.jpg
```

| ไฟล์ | คำอธิบาย |
|---|---|
| `weights/best.pt` ⭐ | ใช้ตัวนี้! — checkpoint ที่ val mAP สูงสุด |
| `weights/last.pt` | weights ของ epoch สุดท้าย |
| `args.yaml` | config ที่ใช้เทรน |
| `results.csv` | log loss/metric แต่ละ epoch |
| `results.png` | กราฟ loss + metric |
| `confusion_matrix.png` | Confusion matrix (ดูบทที่ 8) |
| `F1_curve.png` / `PR_curve.png` | กราฟ F1 และ Precision-Recall |
| `train_batch0.jpg` | ตัวอย่างรูปจาก batch แรกของ train |
| `val_batch0_pred.jpg` | prediction ของ validation set |

---

## 7.8 Validate บน Test Set

```python
best_model = YOLO(f"{PROJECT}/{RUN}/weights/best.pt")

test_results = best_model.val(
    data='/content/accident-dataset/data.yaml',
    split='test',
    project=PROJECT,
    name="test"
)
```

> 💡 **ทำไมเรียก `.val()` ทั้งที่ใช้ test set?**
> ใน Ultralytics, `.val()` เป็นชื่อ method ที่หมายถึง *"evaluation mode"* (ตรงข้ามกับ `.train()` และ `.predict()`) ไม่ใช่ "validation set" — รับ argument `split=` ได้ทั้ง `'val'` (default) และ `'test'` เพื่อบอกว่าจะ evaluate บน split ไหนใน `data.yaml` การตั้งชื่อแบบนี้มาจาก convention ของ PyTorch ที่ `.eval()` คือโหมดประเมิน — ถ้าจะให้สื่อตรงๆ น่าจะชื่อ `.evaluate()` แต่ Ultralytics ใช้ `.val()` ตามประวัติศาสตร์

ผลลัพธ์ตัวอย่าง

```
                 Class     Images  Instances    Box(P      R     mAP50  mAP50-95)
                   all         43         60    0.389    0.42    0.375    0.156
              accident         20         20    0.485    0.65    0.606    0.285
                   car         10         27    0.36     0.148   0.22     0.0755
                  fire         13         13    0.323    0.462   0.30     0.107
```

อ่านยังไง?

- **all** — เฉลี่ยทุก class
- **mAP50 = 0.375** — ดี (ที่ IoU 0.5 โมเดลเก่ง 37.5%)
- **car** มี recall ต่ำมาก (0.148) — แปลว่า "หา car ไม่เจอเยอะ" → อาจต้องเพิ่มรูปของ class นี้
- **accident** ทำได้ดีสุด (mAP50 = 0.606)

> ⚠️ **เหตุผลที่ผลไม่สวยมาก:** dataset นี้เล็กเกินไป (~250 รูป) สำหรับการเรียนการสอน ในงานจริงควรมี ≥ 500-1,000 รูป/class

(บทที่ 8 จะอธิบาย metric เหล่านี้ละเอียด)

---

## 7.9 Inference บนรูปใหม่

```python
from ultralytics import YOLO
from google.colab import files
from pathlib import Path
import matplotlib.pyplot as plt

best_w = f"{PROJECT}/{RUN}/weights/best.pt"
infer_model = YOLO(best_w)

print("Upload 1–5 images for inference:")
uploaded = files.upload()

OUT_DIR = f"{PROJECT}"
Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

CONF = 0.25
IMGSZ = 640

for fname in uploaded.keys():
    results = infer_model.predict(
        source=fname, imgsz=IMGSZ, conf=CONF,
        project=OUT_DIR, name="pred", save=True, exist_ok=True, device=device
    )

    res = results[0]
    plt.figure(figsize=(8, 6))
    plt.imshow(res.plot()[:, :, ::-1])  # BGR → RGB
    plt.title(f"Predictions: {fname} | conf>={CONF}")
    plt.axis("off")
    plt.show()

print("✅ Predictions saved to:", f"{OUT_DIR}/pred")
```

🎯 **ขั้นตอนการทำงาน:**

1. โหลด weight ที่ดีที่สุด (`best.pt`)
2. เปิด dialog upload รูป
3. รัน predict → save รูปที่มี bbox วาดทับลง `runs/pred/`
4. แสดงผลใน notebook

> 💡 ลองอัปโหลดรูปอุบัติเหตุ/ไฟไหม้/รถ จาก Google Image แล้วดูว่าโมเดลตรวจเจอไหม

### ✏️ ความท้าทาย

1. ลองรูปที่มีหลาย class พร้อมกัน → โมเดลตรวจเจอครบไหม?
2. ลด `CONF` เป็น `0.1` → เห็น detection มากขึ้นไหม? false positive เพิ่มไหม?
3. ลองรูปที่ไม่เกี่ยวเลย เช่น แมว → โมเดลไม่ควรตรวจเจออะไร (ถ้าตรวจเจอ = false positive)

---

## 7.10 ดาวน์โหลด weights กลับมาใช้

หลังเทรนเสร็จ download `best.pt` มาเก็บไว้

```python
from google.colab import files
files.download(f"{PROJECT}/{RUN}/weights/best.pt")
```

ครั้งต่อไปก็โหลดมาใช้ได้เลย ไม่ต้องเทรนใหม่

```python
model = YOLO("best.pt")
results = model("new_image.jpg")
```

---

## 7.11 Tips จากประสบการณ์

<details>
<summary><b>Q: เทรนเสร็จแล้วผลห่วย ทำยังไง?</b></summary>

ตามลำดับ:
1. ดูว่ามีรูปพอ/class ไม่บาลานซ์ไหม → เก็บข้อมูลเพิ่ม (ดูบทที่ 9)
2. เพิ่ม epochs (เช่น 100, 150)
3. ลองโมเดลใหญ่ขึ้น `yolo11s` หรือ `yolo11m`
4. เปิด augmentation มากขึ้น
5. ตรวจ label ว่ามีผิดไหม (ดูที่ `train_batch0.jpg`)

</details>

<details>
<summary><b>Q: GPU memory หมด (CUDA out of memory)</b></summary>

- ลด `batch` (เช่น 8 → 4)
- ลด `imgsz` (เช่น 640 → 320)
- เปลี่ยนเป็น `yolo11n` (เล็กที่สุด)

</details>

<details>
<summary><b>Q: เทรนช้ามาก</b></summary>

- ตรวจว่า GPU เปิดอยู่ไหม (`torch.cuda.is_available()`)
- ใช้ Colab Pro ได้ GPU ดีกว่า (V100, A100)
- ใช้ image size เล็กลง

</details>

<details>
<summary><b>Q: Resume การเทรนที่ครั้งก่อนค้างไว้?</b></summary>

ใช้ `resume=True` กับ `last.pt`

```python
model = YOLO('runs/train/weights/last.pt')
model.train(resume=True)
```

</details>

---

## 🎓 สรุปบทนี้ (TL;DR)

```python
# 5 บรรทัดคือ Train YOLO บน custom data!
from ultralytics import YOLO
model = YOLO('yolo11n.pt')                    # โหลด pre-trained
model.train(data='data.yaml', epochs=50)      # fine-tune
results = model.val(split='test')             # ประเมินผล
results = model('new_image.jpg')              # ใช้งาน
```

1. **Mount Drive → unzip → train** เป็น workflow มาตรฐาน
2. ใช้ **Transfer learning** จาก `yolo11n.pt` — เร็วกว่า train from scratch
3. ใช้ **`optimizer='auto'` + patience=20** เป็นค่าเริ่มต้นที่ปลอดภัย
4. เทรนเสร็จได้ `best.pt` → ใช้กับ inference ได้ทันที
5. **ผลขึ้นกับคุณภาพและจำนวนข้อมูล** มากกว่า hyperparameter

---

## 📚 อ่านต่อ

- 📚 [Ultralytics — Train mode](https://docs.ultralytics.com/modes/train/)
- 📚 [Ultralytics — Configuration reference](https://docs.ultralytics.com/usage/cfg/)
- 📚 [Roboflow — How to train YOLO11 on custom data](https://blog.roboflow.com/yolov11-how-to-train-custom-data/)
- 📺 [Roboflow channel](https://www.youtube.com/@Roboflow) — ค้น *"train YOLO11"*
- 📺 [Ultralytics channel](https://www.youtube.com/@Ultralytics) — official tutorials

---

| | |
|---|---|
| ⬅️ ก่อนหน้า | [บทที่ 6 — เตรียมข้อมูลด้วย Roboflow](06-data-preparation-roboflow.md) |
| ➡️ ถัดไป | [บทที่ 8 — ประเมินผลโมเดล](08-evaluation-metrics.md) |
