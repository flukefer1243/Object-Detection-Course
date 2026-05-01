# บทที่ 8 — ประเมินผลโมเดล: Precision, Recall, mAP

> ⏱ เวลาประมาณ 20 นาที
> 🎯 **เป้าหมาย:** เข้าใจ Precision / Recall / F1 / IoU / mAP, อ่าน Confusion Matrix ของ Object Detection ได้, เลือก metric ให้เหมาะกับงาน

---

## 8.1 ทำไมต้องประเมินผล?

หลังเทรนเสร็จ คำถามสำคัญคือ — **"โมเดลของเราเก่งแค่ไหน?"**

ปัญหาคือ — **"เก่ง"** วัดยังไง?
- ตอบถูกบ่อย → แต่ "ตอบถูก" คืออะไร?
- ตำแหน่งกล่องตรง → ตรงแค่ไหน?
- หาวัตถุเจอครบ → "ครบ" คือเท่าไร?

จึงต้องมีตัวเลขที่ชัดเจน: **Precision, Recall, F1, IoU, mAP** ซึ่งเป็นมาตรฐานสากล

---

## 8.2 IoU — Intersection over Union

ก่อนเข้าเรื่อง precision/recall ต้องเข้าใจ **IoU** ก่อน — เป็นหลักการพื้นฐานของ Object Detection

### IoU บอกว่า "กล่องที่ทำนายตรงกับเฉลยแค่ไหน"

มี 2 กล่อง — Ground truth (เฉลย) และ Prediction (ที่ทำนาย) เอามาวางทับกัน

**สูตร:**

```
        Area(intersection)        พื้นที่ที่ทับกัน
IoU = ─────────────────────  =  ──────────────────────
        Area(union)               พื้นที่รวมทั้งสองกล่อง
```

**ค่า IoU อยู่ในช่วง [0, 1]:**

| IoU | ความหมาย |
|---|---|
| 0 | ไม่ทับกันเลย |
| 0.5 | ทับกันครึ่งหนึ่ง (เกณฑ์มาตรฐาน) |
| 1 | ตรงเป๊ะทุกจุด (perfect) |

### Threshold

โดยทั่วไปใช้ **IoU ≥ 0.5** เป็นเกณฑ์ "ทำนายถูก"

| IoU | ตัดสินว่า | คุณภาพ |
|---|---|---|
| ≥ 0.9 | TP | เกือบเป๊ะ |
| 0.7-0.9 | TP | ดีมาก |
| 0.5-0.7 | TP | พอใช้ |
| < 0.5 | FP (มักจะ) | ห่วย / ผิด |

> 📚 **Reference:** [Ultralytics Glossary — IoU](https://www.ultralytics.com/glossary/intersection-over-union)

📺 **คลิปแนะนำ:** ค้น *"intersection over union explained"* บน YouTube — [Aladdin Persson channel](https://www.youtube.com/@AladdinPersson) อธิบายดีมาก

---

## 8.3 4 ผลการทำนาย — TP, FP, FN, TN

ก่อนคำนวณ Precision/Recall ต้องเข้าใจ 4 case นี้ก่อน

|  | **มีของจริง (Ground truth = positive)** | **ไม่มีของจริง (Ground truth = negative)** |
|---|---|---|
| **โมเดลทำนายว่ามี (Predicted positive)** | ✅ **TP** (True Positive) | ❌ **FP** (False Positive) |
| **โมเดลทำนายว่าไม่มี (Predicted negative)** | ❌ **FN** (False Negative) | ✅ **TN** (True Negative) |

### ตัวอย่างใน Object Detection

- **TP** — โมเดลตีกล่อง "หมา" ตรงกับเฉลยที่เป็นหมาจริง (IoU ≥ 0.5) ✅
- **FP** — โมเดลตีกล่อง "หมา" แต่ตรงนั้นเป็นแมว หรือไม่มีอะไรเลย ❌
- **FN** — มีหมาในรูป แต่โมเดลไม่เห็น ❌
- **TN** — **ไม่ define ใน Object Detection** เพราะ "predicted negatives" เป็น space ที่ infinite (ทุกตำแหน่งและทุกขนาดของกล่องที่ไม่ทำนาย = TN หมด ซึ่งนับไม่ได้)

> 💡 **ข้อสังเกต:** ใน Object Detection เราใช้แค่ **TP, FP, FN** — เลยใช้ Precision = TP/(TP+FP) และ Recall = TP/(TP+FN) เท่านั้น ไม่มี Accuracy แบบ classification ที่ต้องใช้ TN

---

## 8.4 Precision และ Recall

![Precision Recall](images/slide-27.png)

### Precision — "ในสิ่งที่โมเดลตอบว่าใช่ มีกี่อันถูกจริง?"

```
                TP
   Precision = ─────────
                TP + FP
```

ตัวอย่าง: โมเดลตี 10 กล่องว่าเป็น "หมา"
- ถูกจริง 7 (TP), ผิด 3 (FP)
- Precision = 7/10 = **0.70**

### Recall — "ในของที่มีอยู่จริง โมเดลหาเจอกี่อัน?"

```
              TP
   Recall = ─────────
            TP + FN
```

ตัวอย่าง: ในภาพมีหมาอยู่ 8 ตัว (เฉลยจริง)
- โมเดลหาเจอ 6 (TP), หาไม่เจอ 2 (FN)
- Recall = 6/8 = **0.75**

### เปรียบเทียบเชิงสัญชาตญาณ

| Metric | คำถามที่ตอบ | กรณีที่อยากให้สูง |
|---|---|---|
| **Precision** | "ที่โมเดลทาย ถูกแค่ไหน?" | เตือนภัยลวง (false alarm) แพง — เช่น **diagnostic confirmation** (ก่อนเริ่มทำเคมีบำบัด) |
| **Recall** | "ของที่มีจริง เจอครบไหม?" | พลาด 1 ครั้งหายนะ — เช่น **medical screening** (มะเร็ง, ไฟไหม้, ระเบิด) — ห้ามพลาด |

> 📌 **ตัวอย่าง medical ที่ขัดกัน 2 case:**
> - **Screening** (ตรวจคัดกรอง): ต้องการ **Recall สูง** — ห้ามพลาดผู้ป่วยจริง ยอมเจอ false alarm บ้าง
> - **Confirmation** (ยืนยันก่อน treatment): ต้องการ **Precision สูง** — ห้ามรักษาคนไม่ป่วย

| สถานการณ์ | ลักษณะของโมเดล |
|---|---|
| Precision สูง · Recall ต่ำ | "ตอบน้อย แต่ตอบถูกหมด" — เน้นความแม่นยำ |
| Precision ต่ำ · Recall สูง | "ตอบเยอะ ครบหมด แต่มี noise" — เน้นความครบถ้วน |

> 📚 **Reference:** [Ultralytics — Performance Metrics](https://docs.ultralytics.com/guides/yolo-performance-metrics/)

---

## 8.5 F1-Score — สมดุลของ Precision และ Recall

> **F1 = harmonic mean ของ Precision และ Recall**

```
              2 × Precision × Recall
   F1 = ─────────────────────────────
              Precision + Recall
```

ตัวอย่าง:
- Precision = 0.70, Recall = 0.75
- F1 = 2 × 0.70 × 0.75 / (0.70 + 0.75) = **0.724**

### ทำไมต้อง harmonic mean ไม่ใช่ค่าเฉลี่ยปกติ?

เพราะ harmonic mean **ลงโทษค่าที่ต่ำ** — ถ้า Precision = 1.0 แต่ Recall = 0.1
- ค่าเฉลี่ยปกติ = (1.0 + 0.1) / 2 = 0.55 (ดูเหมือนพอใช้)
- F1 = 2 × 1.0 × 0.1 / 1.1 = **0.18** (สะท้อนว่าโมเดลห่วยจริง)

> 💡 **F1 ใช้เมื่อ:** อยากได้ "ตัวเลขเดียว" ที่สรุปทั้ง Precision และ Recall

---

## 8.6 Average Precision (AP) และ mAP

> **mAP = mean Average Precision** เป็น **metric หลัก** ของ Object Detection

### Step 1: PR curve ของ 1 class

ทำกราฟ Precision vs Recall โดยปรับ confidence threshold ไปเรื่อยๆ

```
Precision
   1.0 ┤●
       │ ●
       │  ●──●
   0.8 ┤      ●
       │       ●
       │        ●
   0.6 ┤         ●●
       │           ●
       │            ●
   0.4 ┤             ●●
       │                ●
   0.2 ┤                  ●
       │                    ●
   0.0 ┴─────────────────────●──── Recall
       0.0   0.2   0.4   0.6  0.8  1.0

   AP = พื้นที่ใต้กราฟ
```

### Step 2: AP ของ 1 class

> **AP** = พื้นที่ใต้ PR curve

- AP สูง → กราฟห้อยอยู่ใกล้มุมขวาบน (P สูง R สูง พร้อมๆ กัน)
- AP ต่ำ → กราฟลงต่ำ

### Step 3: mAP — เฉลี่ยข้ามทุก class

```
              AP_class1 + AP_class2 + ... + AP_classN
   mAP = ──────────────────────────────────────────────
                              N
```

### Step 4: mAP@50 vs mAP@50-95

| Metric | ความหมาย | ความเข้มงวด |
|---|---|---|
| **mAP@50** | mAP ที่ IoU = 0.5 (ทำนายถูกถ้า IoU ≥ 0.5) | ผ่อน (lenient) |
| **mAP@50-95** | mAP เฉลี่ยที่ IoU = {0.5, 0.55, 0.6, ..., 0.95} | **เข้มงวดมาก** ⭐ |

> ⭐ **mAP@50-95 = primary metric ของ COCO** — ทุก paper ใช้ตัวนี้เปรียบเทียบ

ตัวอย่างจาก validation ในบท 7:
```
                 Class     Images  Instances    Box(P     R     mAP50  mAP50-95)
                   all         43         60    0.389  0.42   0.375    0.156
              accident         20         20    0.485  0.65   0.606    0.285
                   car         10         27    0.36   0.148  0.22     0.0755
                  fire         13         13    0.323  0.462  0.30     0.107
```

อ่าน:
- mAP50 ของ accident = 0.606 → ที่ IoU 0.5 ทำได้ดีพอใช้
- mAP50-95 ของ accident = 0.285 → ที่ IoU เข้มงวด ทำได้แค่ 28% (ห่างจาก mAP50 มาก = box ตำแหน่งไม่เป๊ะ)

> 📚 **Reference:** [COCO detection eval](https://cocodataset.org/#detection-eval) | [Ultralytics — Performance metrics](https://docs.ultralytics.com/guides/yolo-performance-metrics/)

📺 **คลิปแนะนำ:** ค้น *"mean average precision explained"* บน YouTube — [Aladdin Persson channel](https://www.youtube.com/@AladdinPersson) มี deep dive

---

## 8.7 Confusion Matrix

![Confusion matrix](images/slide-28.png)

> **Confusion Matrix** = ตารางสรุปว่าโมเดล "ทำนาย" ตรงกับ "ความจริง" แค่ไหน ในแต่ละ class

### ตัวอย่าง 3 classes (Cat, Dog, Horse)

> ⚠️ **Ultralytics convention:** ในไฟล์ `runs/train/confusion_matrix.png` ที่จะเจอจริง Ultralytics จัด **rows = Predicted (โมเดลทาย), columns = True (ความจริง)** — ในบทนี้เราจะใช้ convention เดียวกันเพื่ออ่านไฟล์ที่ได้ออกมาตรงๆ

| Predicted ↓ \ True → | Cat (เฉลย 10) | Dog (เฉลย 12) | Horse (เฉลย 10) |
|---|---|---|---|
| **Cat** (ทาย 10) | **8** ✅ | 2 | 0 |
| **Dog** (ทาย 13) | 1 | **10** ✅ | 2 |
| **Horse** (ทาย 9) | 1 | 0 | **8** ✅ |

**อ่านยังไง:**
- ตำแหน่ง (Cat, Cat) = 8 → ทาย Cat 8 ครั้ง และเป็น Cat จริง (ถูก)
- ตำแหน่ง (Dog, Cat) = 1 → ทาย Dog 1 ครั้ง แต่ความจริงเป็น Cat (ผิด)
- ตำแหน่ง (Horse, Cat) = 1 → ทาย Horse 1 ครั้ง แต่ความจริงเป็น Cat (ผิด)
- **คอลัมน์ Cat รวม = 10** ตรงกับเฉลย Cat ทั้งหมด ✓
- **เส้นทแยง (diagonal) = ถูกหมด** → ยิ่งเข้มยิ่งดี

### Confusion Matrix ของ Object Detection (Ultralytics)

ต่างจาก classification ตรงที่มีแถว/คอลัมน์ **"background"** เพิ่มเข้ามา

| Predicted ↓ \ True → | Cat | Dog | Horse | Background |
|---|---|---|---|---|
| **Cat** | 8 | 2 | 0 | **3** ← FP |
| **Dog** | 1 | 10 | 0 | **1** ← FP |
| **Horse** | 1 | 0 | 8 | **2** ← FP |
| **Background** | 0 | 0 | **2** ← FN | — |

- **คอลัมน์ Background** → **False Positive (FP)** = ความจริงไม่มีอะไร (background) แต่โมเดลทายว่ามีวัตถุ — เช่น (Cat row, Background col) = 3 หมายถึง "โมเดลทาย cat ขึ้นมาเอง 3 ครั้ง ทั้งที่ไม่มีอะไรอยู่"
- **แถว Background** → **False Negative (FN)** = ความจริงมีวัตถุ แต่โมเดลทายว่าเป็น background (มองข้ามไป) — เช่น (Background row, Horse col) = 2 หมายถึง "มี horse จริง 2 ตัว แต่โมเดลไม่เห็น"

> 📚 **Reference:** [Ultralytics — Confusion Matrix](https://www.ultralytics.com/glossary/confusion-matrix)

📺 **คลิปแนะนำ:** ค้น *"confusion matrix explained"* บน YouTube — [StatQuest channel](https://www.youtube.com/@statquest) มี content ดีมาก

---

## 8.8 ดู results.png ของ Ultralytics

หลังเทรน Ultralytics จะ generate กราฟครบทุกแบบใน `runs/train/`

| ไฟล์ | แสดงอะไร |
|---|---|
| `results.png` | Loss + metric ตาม epochs |
| `confusion_matrix.png` | Confusion matrix (ทั้งจำนวน + normalized) |
| `PR_curve.png` | Precision-Recall curve ของแต่ละ class |
| `F1_curve.png` | F1 vs confidence threshold |
| `P_curve.png` | Precision vs confidence |
| `R_curve.png` | Recall vs confidence |

ตัวอย่างการอ่าน `results.png` — ดู trend แล้วสรุปได้ทันที

| กราฟ | trend ที่ต้องการ |
|---|---|
| `box_loss` (ตำแหน่งกล่อง) | **ลดลงเรื่อยๆ** = ดี |
| `cls_loss` (classification) | **ลดลงเรื่อยๆ** = ดี |
| `dfl_loss` (distribution focal) | **ลดลงเรื่อยๆ** = ดี |
| `mAP@50` | **เพิ่มขึ้นเรื่อยๆ** = ดี |
| `mAP@50-95` | **เพิ่มขึ้นเรื่อยๆ** = ดี |

---

## 8.9 เลือก metric ให้เหมาะกับงาน

| งาน | metric หลัก | เหตุผล |
|---|---|---|
| งานทั่วไป / paper | **mAP@50-95** | มาตรฐานสากล (COCO) |
| Detection ความเร็วสำคัญ | mAP@50 | ผ่อนเรื่องตำแหน่ง |
| Medical screening (มะเร็ง, ไฟไหม้, ระเบิด) | **Recall** | ห้ามพลาด |
| Medical confirmation (ก่อน treatment) | **Precision** | ห้าม false alarm |
| Spam / Alert (false alarm แพง) | **Precision** | ต้องไม่ทาย dud |
| ดูภาพรวม | **F1** | สมดุล |
| งานที่มีหลาย class ไม่บาลานซ์ | mAP per class | ดู class ที่อ่อน |

---

## 🎓 สรุปบทนี้ (TL;DR)

1. **IoU** = วัดว่ากล่องที่ทำนายทับเฉลยแค่ไหน → threshold ปกติ 0.5
2. **TP/FP/FN** = 3 case ที่ใช้คำนวณ Precision/Recall
3. **Precision** = "ทายแล้วถูกแค่ไหน" | **Recall** = "เจอของครบไหม"
4. **F1** = harmonic mean ของ P/R — ตัวเลขสรุป
5. **mAP@50** = โล่ง | **mAP@50-95** ⭐ = เข้มงวด มาตรฐานวงการ
6. **Confusion Matrix** ของ detection มี "background" เพิ่ม → FP/FN
7. Ultralytics generate กราฟทั้งหมดให้อัตโนมัติใน `runs/train/`

---

## 📚 อ่านต่อ

- 📚 [Ultralytics — Performance Metrics](https://docs.ultralytics.com/guides/yolo-performance-metrics/)
- 📚 [COCO eval](https://cocodataset.org/#detection-eval)
- 📚 [Roboflow — What is mAP?](https://blog.roboflow.com/mean-average-precision/)
- 📺 [Aladdin Persson channel](https://www.youtube.com/@AladdinPersson) — ค้น *"mAP"*, *"IoU"*
- 📺 [StatQuest channel](https://www.youtube.com/@statquest) — Precision/Recall/F1, Confusion Matrix

---

| | |
|---|---|
| ⬅️ ก่อนหน้า | [บทที่ 7 — 🧪 Lab: Train Custom YOLO](07-training-custom-yolo.md) |
| ➡️ ถัดไป | [บทที่ 9 — ปรับปรุงประสิทธิภาพโมเดล](09-improve-model.md) |
