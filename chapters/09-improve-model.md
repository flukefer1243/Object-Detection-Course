# บทที่ 9 — ปรับปรุงประสิทธิภาพโมเดล

> ⏱ เวลาประมาณ 15 นาที
> 🎯 **เป้าหมาย:** วินิจฉัยปัญหา Overfitting / Underfitting จาก loss curve, รู้วิธีแก้ปัญหาทั้งจากด้านข้อมูลและ hyperparameter

---

## 9.1 Overfitting และ Underfitting

ปัญหาที่พบบ่อยที่สุดของการเทรนโมเดล Deep Learning คือ **โมเดลไม่ generalize**

![Overfitting](images/slide-25.png)

### Underfitting — โมเดล "ไม่ฉลาดพอ"

> Train loss สูง, Validation loss สูง — โมเดล**เรียนไม่จับ pattern**

| Loss | ช่วงต้น | ช่วงท้าย |
|---|---|---|
| Train loss | สูง | **ยังสูง** ❌ |
| Validation loss | สูง | **ยังสูง** ❌ |

→ **loss สูงทั้งคู่ = โมเดลห่วยทั้งคู่ = Underfitting**

**สาเหตุ:**
- โมเดลเล็กเกินไป (capacity ไม่พอ)
- เทรนน้อยเกินไป (epochs น้อย)
- Learning rate ไม่เหมาะ

**วิธีแก้:**
- ใช้โมเดลใหญ่ขึ้น (`yolo11n` → `yolo11s` → `yolo11m`)
- เทรนนานขึ้น (เพิ่ม epochs)
- ปรับ learning rate

### Overfitting — โมเดล "ท่องจำ"

![Overfitting](images/slide-29.png)

> Train loss ต่ำ, Validation loss สูง — โมเดล**จำข้อมูลเทรนเก่ง แต่ใช้กับข้อมูลใหม่ไม่ได้**

| Loss | ช่วงต้น | กลาง | ช่วงท้าย |
|---|---|---|---|
| Train loss | สูง | ลด | **ต่ำมาก** ✅ |
| Validation loss | สูง | ลด | **กลับสูง** ❌ |

→ Validation loss เริ่มเป็น **"ตัว U"** — จุดต่ำสุดคือ epoch ที่ควรหยุดเทรน (**early stopping**)

**สาเหตุ:**
- ข้อมูลน้อยเกินไป
- Class ไม่บาลานซ์
- โมเดลใหญ่เกินกับ dataset
- เทรนนานเกินไป

> 💡 **สัญญาณ classic:** Train loss ลดลงเรื่อยๆ แต่ Val loss นิ่งหรือเพิ่มขึ้น — เป็นรูป "U" ของ val curve

> 📚 **Reference:** [Google ML Crash Course — Interpreting Loss Curves](https://developers.google.com/machine-learning/crash-course/overfitting/interpreting-loss-curves)

📺 **คลิปแนะนำ:** ค้น *"overfitting underfitting explained"* บน YouTube — มี content ดีจาก [IBM Technology channel](https://www.youtube.com/@IBMTechnology) และ [StatQuest](https://www.youtube.com/@statquest)

### สรุป — โมเดลที่เก่ง vs ไม่เก่ง

| สภาพ | Train loss | Val loss | วินิจฉัย |
|---|---|---|---|
| ✅ **เก่ง** | ต่ำ | ต่ำ | ฝึกสำเร็จ |
| ❌ **Underfitting** | สูง | สูง | โมเดลเรียนไม่ทัน |
| ❌ **Overfitting** | ต่ำ | สูง | โมเดลท่องจำ |
| 🤔 **ผิดปกติ** | สูง | ต่ำ | บัค (data leakage หรือ split ผิด) |

---

## 9.2 6 วิธีปรับปรุงโมเดลให้ดีขึ้น

![Improve performance](images/slide-30.png)

### วิธีที่ 1: เก็บข้อมูลเพิ่ม (โดยเฉพาะ class ที่อ่อน)

**ดูที่ไหนรู้ว่า class ไหนอ่อน?**

จาก validation output ในบทที่ 7:

```
                 Class     Images  Instances    Box(P     R    mAP50  mAP50-95)
                   all         43         60    0.389  0.42   0.375    0.156
              accident         20         20    0.485  0.65   0.606    0.285  ← ดี
                   car         10         27    0.36   0.148  0.22     0.0755 ← อ่อน!
                  fire         13         13    0.323  0.462  0.30     0.107
```

→ **car มี mAP ต่ำสุด + recall แค่ 0.148** = หา car ไม่เจอเยอะ

**Action:** เก็บรูปรถเพิ่มอีก 100-200 รูป (มุมต่างกัน, ระยะต่างกัน, แสงต่างกัน)

> 💡 **Rule of thumb:** เพิ่มข้อมูลคุณภาพดี **ดีกว่า tune hyperparameter** เกือบทุกครั้ง

### วิธีที่ 2: ปรับปรุงคุณภาพ Label

> **"Label ผิด → โมเดลเรียนผิด"**

ตรวจสอบว่า label ใน Roboflow:

- ✅ **Tight bounding box** — กล่องพอดีกับวัตถุ ไม่หลวมเกิน ไม่ตัดของ
- ✅ **Class ID ถูกต้อง** — ไม่ผิดประเภท
- ✅ **ครบทุกวัตถุในรูป** — ไม่มี missed annotation
- ✅ **ขนาดต่ำสุด** — วัตถุที่เล็กเกิน (< 1% ของภาพ) ตัดทิ้งได้

วิธีตรวจ: เปิด `runs/train/train_batch0.jpg` ดู — Ultralytics แสดง label จริงทาบบนรูป จะเห็นว่าผิดตรงไหน

### วิธีที่ 3: Data Augmentation มากขึ้น

ถ้าข้อมูลน้อยจริงๆ — ใช้ augmentation ช่วย

```python
model.train(
    data='data.yaml',
    epochs=100,
    # เพิ่ม augmentation
    mosaic=1.0,        # default
    mixup=0.15,        # ผสม 2 รูปกัน 15%
    copy_paste=0.3,    # ⚠️ ใช้ได้เฉพาะ dataset ที่มี segmentation mask
                       #    ถ้า labels เป็น bbox อย่างเดียว → จะถูก ignore เงียบๆ
    degrees=10,        # หมุน ±10°
    translate=0.2,     # เลื่อน 20%
    scale=0.5,         # ย่อ-ขยาย 50%
    fliplr=0.5,        # default
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
)
```

> ⚠️ Augmentation มาก = noise มาก ถ้า dataset ใหญ่อยู่แล้ว ไม่ต้องใส่เยอะ

> 📚 **Reference:** [Ultralytics — Data Augmentation Guide](https://docs.ultralytics.com/guides/yolo-data-augmentation/)

### วิธีที่ 4: ปรับ Hyperparameters

```python
model.train(
    data='data.yaml',
    epochs=100,         # เพิ่มจาก 50 → 100
    batch=16,           # ลองปรับ — ใหญ่ขึ้นถ้ามี GPU memory
    imgsz=640,          # ลอง 800 ถ้าวัตถุเล็ก
    lr0=0.01,           # learning rate เริ่มต้น (SGD default)
    lrf=0.01,           # learning rate ratio ที่ epoch สุดท้าย
                        # (final_lr = lr0 × lrf = 0.01 × 0.01 = 0.0001)
    optimizer='auto',   # ปลอดภัยสุด — ให้ Ultralytics เลือกเอง
    patience=30,        # รอเพิ่ม
)
```

| Hyperparameter | ตัวอย่างที่ดี | เมื่อปรับ |
|---|---|---|
| `epochs` | 50-300 | ตามขนาด dataset |
| `imgsz` | 640, 800, 1280 | เพิ่มถ้าวัตถุเล็ก |
| `batch` | 8-32 | ใหญ่ที่สุดที่ GPU รับได้ |
| `lr0` | 0.01 (SGD) / 0.001 (Adam) | ลดถ้า loss กระโดด |
| `lrf` | 0.01-0.1 | factor ของ lr ตอน end (= lr0 × lrf) |
| `optimizer` | `auto` (แนะนำ) / SGD / AdamW | ใช้ `auto` ปลอดภัย |

> 📺 ค้น *"YOLO hyperparameter tuning"* บน YouTube — channel แนะนำ: [Roboflow](https://www.youtube.com/@Roboflow), [Ultralytics](https://www.youtube.com/@Ultralytics)

### วิธีที่ 5: ทำชุดข้อมูลให้สมดุล (Class Balance)

ถ้าจำนวนรูปแต่ละ class ต่างกันมาก โมเดลจะ bias ไปทาง class ที่เยอะ

**ตัวอย่าง:** car 1,000 รูป, fire 50 รูป → โมเดลจะเก่ง car มาก, fire ห่วยมาก

**วิธีแก้ (เรียงจากที่แนะนำ → หลีกเลี่ยง):**
1. ✅ **เก็บ fire เพิ่ม** จนใกล้เคียง car — วิธีที่ดีที่สุด เพราะข้อมูลในงาน detection ส่วนใหญ่หายาก
2. ✅ **Oversample** class น้อย — ทำซ้ำรูป fire (ผ่าน augmentation ให้ unique) แทนที่จะลด car
3. ⚠️ **Weighted loss** (advanced) — เพิ่ม weight ให้ class น้อย ใน Ultralytics ใช้ `cls=` argument ปรับค่า
4. ❌ **อย่า downsample car ลง** — เป็นทางที่ทำได้ง่าย แต่ทิ้ง information ไป โดยเฉพาะใน object detection ที่ข้อมูลหายากอยู่แล้ว ใช้เฉพาะกรณี class ส่วนใหญ่เยอะแบบ extreme (เช่น 100,000 vs 100)

> 📚 **Reference:** [Roboflow — Class balance in object detection](https://blog.roboflow.com/handling-unbalanced-classes/)

### วิธีที่ 6: เลือกโมเดลให้เหมาะกับงาน

| ปัญหา | แก้ด้วย |
|---|---|
| Underfitting (โมเดลไม่ฉลาด) | ใช้โมเดลใหญ่ขึ้น: n → s → m → l → x |
| Overfitting (โมเดลท่องจำ) | ใช้โมเดลเล็กลง + augment + ข้อมูลเพิ่ม |
| ตรวจวัตถุเล็ก (small object) | เพิ่ม `imgsz` (เช่น 1280) |
| ความเร็วสำคัญ | ใช้ `yolo11n` หรือ `yolo11s` |

---

## 9.3 Workflow แนะนำ — เมื่อผลโมเดลไม่ดี

```mermaid
flowchart TD
    Start["เทรนเสร็จ → ดู results.png"]
    Start --> UF["<b>Train loss สูง + Val loss สูง</b><br/>= Underfitting"]
    Start --> OF["<b>Train loss ต่ำ + Val loss สูง</b><br/>= Overfitting"]
    UF --> UFFix["• โมเดลใหญ่ขึ้น<br/>• epoch มากขึ้น<br/>• ปรับ lr<br/>• ตรวจ label ครบไหม"]
    OF --> OFFix["• เก็บข้อมูลเพิ่ม<br/>• Augmentation<br/>• Early stopping<br/>• โมเดลเล็กลง<br/>• Class balance"]
    UFFix --> Last
    OFFix --> Last["<b>ถ้ายังไม่ดี</b><br/>• ตรวจคุณภาพ label<br/>• ดู confusion matrix<br/>• เก็บข้อมูลของ class ที่อ่อน"]
    style UF fill:#fecaca,stroke:#ef4444,color:#000
    style OF fill:#fef3c7,stroke:#f59e0b,color:#000
```

---

## 9.4 Checklist ก่อนยอมแพ้

ถ้าผลยังไม่ดีหลังทำทุกอย่างแล้ว ตรวจอันสุดท้าย

- [ ] รูปใน train ปนเข้า val/test ไหม? (data leakage)
- [ ] Label ตรงกับรูป (ชื่อไฟล์ตรงกัน) ไหม?
- [ ] Class ID ใน label ตรงกับ `names` ใน data.yaml?
- [ ] มี class เดียวกันที่ label ขัดแย้งกันไหม?
- [ ] รูป corrupted ไหม? (Ultralytics จะแจ้งเตือน)
- [ ] Test set มาจาก distribution เดียวกับ train ไหม?

---

## 9.5 ตัวอย่าง — แก้โมเดลในแลปบทที่ 7

จากผล test ในบทที่ 7

```
                 Class     Images  Instances    Box(P     R     mAP50  mAP50-95)
                   all         43         60    0.389  0.42    0.375    0.156
              accident         20         20    0.485  0.65    0.606    0.285  ✅
                   car         10         27    0.36   0.148   0.22     0.0755 ❌
                  fire         13         13    0.323  0.462   0.30     0.107  ⚠️
```

### Action plan

1. **เก็บข้อมูล "car" เพิ่ม** — รูปรถยนต์หลายมุม หลายระยะ ~100-200 รูป
2. **เก็บข้อมูล "fire" เพิ่ม** — ไฟไหม้ขนาดต่างๆ มุมต่างๆ ~100 รูป
3. **เพิ่ม epochs** จาก 50 → 100 พร้อม `patience=30`
4. **ใช้ augmentation เต็มที่** เพราะ dataset ยังเล็ก
5. **อัพเกรดโมเดล** จาก `yolo11n.pt` → `yolo11s.pt`

```python
model = YOLO('yolo11s.pt')                 # ← ใหญ่ขึ้น
results = model.train(
    data='data.yaml',
    epochs=100,                             # ← เพิ่ม
    imgsz=640,
    batch=16,
    optimizer='auto',                       # ← Ultralytics เลือก SGD/AdamW + lr ที่เหมาะ
    patience=30,                            # ← ทนเพิ่ม
    mosaic=1.0,
    mixup=0.15,                             # ← เปิด mixup
    # copy_paste=0.3,                       # ← ข้ามไปก่อน — ใช้ได้เฉพาะ segmentation labels
)
```

→ ลองรันใหม่ ดูว่าผลดีขึ้นไหม

---

## 9.6 บทบาทของ Experiment Tracking

ในงานวิจัยจริง คุณจะลองหลาย hyperparameter combination — จัดการได้ยากมาก

แนะนำ tools:

| Tool | จุดเด่น |
|---|---|
| **Weights & Biases (wandb)** | Industry standard, free tier ใหญ่ ใช้ได้กับ Ultralytics |
| **MLflow** | Open source, self-host ได้ |
| **TensorBoard** | บันทึกมาให้แล้ว ใน Ultralytics |
| **Comet** | คล้าย W&B |

Ultralytics + W&B:
```python
import wandb
wandb.login()
model.train(data='data.yaml', epochs=50, project='wandb-yolo')
# → metric/loss ทั้งหมดจะ stream ขึ้น dashboard ของ wandb
```

> 📚 **Reference:** [Ultralytics + W&B](https://docs.ultralytics.com/integrations/weights-biases/)

---

## 🎓 สรุปบทนี้ (TL;DR)

1. **Underfitting** = โมเดลไม่ฉลาดพอ (loss สูงทั้งคู่) → ใช้โมเดลใหญ่ขึ้น, เทรนนานขึ้น
2. **Overfitting** = โมเดลท่องจำ (train ต่ำ val สูง) → เก็บข้อมูลเพิ่ม, augment, early stopping
3. **6 วิธีปรับปรุง:** ข้อมูลเพิ่ม → label สะอาด → augment → tune hyperparameter → balance class → เลือกโมเดลถูก
4. **กฎ 80/20:** 80% ของผล = data quality + quantity, 20% = hyperparameter
5. ตรวจ **train_batch0.jpg** เพื่อ debug label ผิด
6. ใช้ **W&B / MLflow** ติดตาม experiment ในงานจริง

---

## 📚 อ่านต่อ

- 📚 [Ultralytics — Tips for Best Training Results](https://docs.ultralytics.com/yolov5/tutorials/tips_for_best_training_results/)
- 📚 [Google — Interpreting Loss Curves](https://developers.google.com/machine-learning/crash-course/overfitting/interpreting-loss-curves)
- 📚 [IBM — Overfitting vs Underfitting](https://www.ibm.com/think/topics/overfitting-vs-underfitting)
- 📚 Andrew Ng — *ML Yearning* (free book) [deeplearning.ai/machine-learning-yearning](https://www.deeplearning.ai/machine-learning-yearning/)
- 📺 [DeepLearningAI YouTube channel](https://www.youtube.com/@Deeplearningai) — playlist *"Improving Deep Neural Networks"* สอน hyperparameter tuning โดย Andrew Ng

---

## 🎉 จบคอร์ส!

![End](images/slide-31.png)

ยินดีด้วย! 🎊 ตอนนี้คุณ:

✅ เข้าใจ Object Detection / YOLO ตั้งแต่ทฤษฎีถึง production
✅ ใช้ Pre-trained YOLO ตรวจจับวัตถุได้
✅ เตรียม dataset + annotate ผ่าน Roboflow ได้
✅ Train YOLO ด้วย custom dataset ของตัวเองได้
✅ ประเมินผล + diagnose ปัญหาโมเดลได้
✅ รู้วิธีปรับปรุงโมเดลให้ดีขึ้น

### Next Steps

1. **ทำโปรเจกต์ของตัวเอง** — เลือกปัญหาที่ตัวเองสนใจ → เก็บข้อมูล → ทำตามแลปบท 6-8
2. **ลองโมเดลอื่น** — YOLO-World (open vocabulary), Mask R-CNN (segmentation), DETR (Transformer-based)
3. **Deploy** โมเดลขึ้น production — ดู [Ultralytics Hub](https://hub.ultralytics.com/), [Roboflow Inference](https://inference.roboflow.com/)
4. **อ่าน paper** — เริ่มจาก [YOLO original (1506.02640)](https://arxiv.org/abs/1506.02640) → YOLOv4 → YOLOv8

> 💬 **คำคมส่งท้าย** จากผู้สอน
> *"YOLO เป็นเพียง 1 ใน hundreds ของโมเดล Computer Vision — สิ่งที่สำคัญกว่าคือทักษะการ frame ปัญหา, จัดการข้อมูล, และวินิจฉัยผลลัพธ์ได้ ทักษะเหล่านี้ใช้ได้กับโมเดลทุกตัวในอนาคต"*

---

| | |
|---|---|
| ⬅️ ก่อนหน้า | [บทที่ 8 — ประเมินผลโมเดล](08-evaluation-metrics.md) |
| 🏠 หน้าหลัก | [README](../README.md) |
