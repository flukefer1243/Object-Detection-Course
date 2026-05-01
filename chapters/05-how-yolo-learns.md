# บทที่ 5 — Neural Network และ YOLO เรียนรู้ได้อย่างไร

> ⏱ เวลาประมาณ 20 นาที
> 🎯 **เป้าหมาย:** เข้าใจ Neural Network ระดับ intuition, รู้ว่า YOLO เรียนรู้จากข้อมูลผ่าน loss + backpropagation อย่างไร, รู้จัก batch / epoch

---

## 5.1 Neural Network คืออะไร? (เข้าใจใน 5 นาที)

![Neural network](images/slide-22.png)

YOLO เป็นโมเดลแบบ **Deep Learning** ซึ่งใช้โครงสร้างชื่อ **Neural Network** ที่ได้แรงบันดาลใจจากเส้นประสาทของมนุษย์

### โครงสร้างพื้นฐาน

```mermaid
flowchart LR
    A["Input Layer<br/>(รูปภาพ 🖼)"] --> B["Hidden Layer 1<br/>(สกัด feature เบื้องต้น)"]
    B --> C["Hidden Layer 2<br/>(สกัด feature ซับซ้อน)"]
    C --> D["Output Layer<br/>(ตอบว่า 'นี่คือแมว 🐱'<br/>พร้อมตำแหน่ง)"]
```

### 3 ชั้นหลักของ Neural Network

| ชั้น | หน้าที่ | ตัวอย่าง |
|---|---|---|
| **Input layer** | รับข้อมูลเข้า | pixel ของรูป (เช่น 640×640×**3** = 1,228,800 ค่า — ×3 มาจากภาพสี **RGB** มี 3 channels: Red, Green, Blue) |
| **Hidden layer(s)** | ประมวลผลและสกัด feature | YOLO11 มีร้อยกว่าชั้น |
| **Output layer** | ให้คำตอบสุดท้าย | bounding boxes + class + confidence |

### Neuron 1 ตัวทำงานอย่างไร?

```mermaid
flowchart LR
    X1["x₁"] -- "w₁" --> S
    X2["x₂"] -- "w₂" --> S
    X3["x₃"] -- "w₃" --> S
    S["Σ + bias<br/>(รวมค่า)"] --> A["σ<br/>(activation)"]
    A --> O["output"]
```

**สูตร:** `output = σ(w₁·x₁ + w₂·x₂ + w₃·x₃ + b)`

> 💡 **`σ` (sigma) คืออะไร?** เป็นสัญลักษณ์ของ **activation function** — เป็น "ตัวบีบ" ที่แปลงค่า output ให้อยู่ในช่วงที่กำหนด เช่น Sigmoid บีบให้อยู่ระหว่าง 0–1, ReLU ตัดค่าลบทิ้ง — ความสำคัญคือทำให้ neural network เรียนรู้ **non-linear pattern** ได้ (ถ้าไม่มี — network ทั้งหมดจะเป็นแค่สมการเส้นตรง)

- `xᵢ` = input จากเซลล์ก่อนหน้า
- `wᵢ` = **weight** (ค่าที่เรียนรู้ได้)
- `b` = **bias**
- `σ` = activation function (เช่น ReLU, Sigmoid) — ทำให้ network เรียนรู้ pattern ที่ไม่เป็นเส้นตรงได้

> 📺 **คลิปแนะนำ (must watch):** [3Blue1Brown channel](https://www.youtube.com/@3blue1brown) — playlist *"Neural Networks"*
> เป็นคลิปอธิบาย Neural Network ที่ดีที่สุดในโลก (มี subtitle ไทย) — เริ่มที่ตอน 1 *"But what is a neural network?"*

> 📚 **Free book:** Michael Nielsen — *Neural Networks and Deep Learning*. [neuralnetworksanddeeplearning.com](http://neuralnetworksanddeeplearning.com/)

### Convolutional Neural Network (CNN) — สำหรับรูปภาพโดยเฉพาะ

YOLO ใช้ CNN ซึ่งเป็น Neural Network ชนิดพิเศษสำหรับงานภาพ — สกัด feature จาก low-level → high-level เป็นชั้นๆ

```mermaid
flowchart TD
    I["รูป 640×640×3"] --> C1["Conv Layer 1<br/>สกัด edge/ขอบ"]
    C1 --> C2["Conv Layer 2<br/>สกัด texture/ลวดลาย"]
    C2 --> C3["Conv Layer 3<br/>สกัด part: ตา หู หาง"]
    C3 --> Cdot["..."]
    Cdot --> F["Final Layer<br/>'นี่คือแมว 🐱'"]
```

> 📺 [3Blue1Brown channel](https://www.youtube.com/@3blue1brown) — มีตอนอธิบาย Convolution ใน playlist Neural Networks

---

## 5.2 YOLO เรียนรู้ได้อย่างไร? — วงจร Training

![Training loop](images/slide-23.png)

หัวใจของการสอนโมเดลให้ฉลาดขึ้น คือ **วงจร 5 ขั้นตอนนี้** ทำซ้ำหลายๆ รอบ

```mermaid
flowchart TD
    S1["<b>1. Input data</b><br/>รูปจาก dataset"]
    S2["<b>2. Predicted results</b><br/>โมเดลเดา bbox + class<br/>เช่น dog 0.7, cat 0.3"]
    S3["<b>3. Loss</b><br/>วัดความผิดพลาด<br/>(ที่เดา vs ความจริง)"]
    S4["<b>4. Back-propagation</b><br/>คำนวณว่า weight ไหนผิด<br/>ต้องแก้เท่าไร"]
    S5["<b>5. Update weights</b><br/>ปรับ weight ให้ถูกขึ้น"]
    S1 --> S2 --> S3 --> S4 --> S5
    S5 -.->|"ทำซ้ำหลายล้านรอบ"| S1
```

### 5 ขั้นตอนของ Training (จากสไลด์)

1. **โมเดล YOLO รับภาพ** เข้ามา (input layer)
2. **ประมวลผล + แสดงผลการตรวจจับ** ออกมา (forward pass)
3. **เปรียบเทียบผลลัพธ์ที่ได้กับเฉลย (ground truth)** — ตัวเลขความผิดพลาดเรียกว่า **Loss**
4. **ทำการประมวลผลแพร่กลับ (Back Propagation)** — คำนวณว่าน้ำหนัก (weight) ตัวไหนต้องปรับเท่าไร
5. **อัพเดทค่าของแต่ละเซลล์** (weight) — ทำต่อไปอีกหลายๆ รอบจนกว่าจะแม่นยำพอ

> 💡 **คำเปรียบเทียบ:** เหมือนสอนน้องตอบโจทย์เลข
> - น้องเดาคำตอบ → ครูเฉลยว่าผิดเท่าไร (loss) → ครูชี้จุดที่คิดผิด (backprop) → น้องปรับวิธีคิด (update weights) → ทำโจทย์ข้อใหม่

> 📚 **Reference:** Stanford CS231n — [Backpropagation, Intuitions](https://cs231n.github.io/optimization-2/)

📺 **คลิปแนะนำ (อธิบาย backprop):** [3Blue1Brown channel](https://www.youtube.com/@3blue1brown) — playlist *"Neural Networks"* (ตอน 3-4 อธิบาย backprop)

---

## 5.3 พารามิเตอร์พื้นฐาน — Batch และ Epoch

![Batch vs Epoch](images/slide-24.png)

ตอนเทรน โมเดลไม่ได้รับรูปทีละ 1 รูป และไม่ใช่ทีเดียวทุกรูป — แต่จะทำเป็น **batch**

### Batch (แบทช์)

> **กลุ่มตัวอย่างข้อมูลเล็กๆ ที่ถูกนำมาใช้ร่วมกันในหนึ่งขั้นตอนการฝึก (training step)**

ตัวอย่าง: ถ้ามีรูป 1,000 รูป และกำหนด `batch_size = 100`
- ใน 1 step โมเดลจะดูรูป 100 รูปก่อน → คำนวณ loss → update weights
- จะใช้ **10 steps** เพื่อดูข้อมูลครบ 1,000 รูป

### Epoch (อีพ็อค)

> **การวนข้อมูลทั้งหมดในชุดข้อมูล (dataset) ครบหนึ่งรอบ**

ตัวอย่าง: dataset 1,000 รูป + `batch_size = 100`
- 10 steps = 1 epoch
- ถ้ากำหนด `epochs = 50` → โมเดลจะเห็นรูปทั้งหมด **50 รอบ**

**ตัวอย่าง:** Dataset 1,000 รูป, `batch_size=100`, `epochs=50`

| Epoch | Steps |
|---|---|
| Epoch 1 | `[batch1] [batch2] ... [batch10]` (10 steps) |
| Epoch 2 | `[batch1] [batch2] ... [batch10]` (10 steps) |
| ... | ... |
| Epoch 50 | `[batch1] [batch2] ... [batch10]` (10 steps) |
| **รวม** | **500 training steps** |

### ทำไมต้องแบ่งเป็น batch ไม่ใช้ทั้งหมดทีเดียว?

| ขนาด batch | ข้อดี | ข้อเสีย |
|---|---|---|
| **เล็กมาก (1)** = SGD | ใช้ memory น้อย, มี noise = generalization ดี | ช้ามาก, gradient กระเด็น |
| **ปานกลาง (16-256)** ✅ | สมดุลทุกอย่าง | (ค่า default) |
| **ใหญ่มาก (= dataset)** | gradient เรียบ | ใช้ memory เยอะ, **generalization gap** สูง (overfit ง่ายขึ้น — Keskar et al. 2017) |

> 📚 **Reference:**
> - [Machine Learning Mastery — Batch vs Epoch](https://machinelearningmastery.com/difference-between-a-batch-and-an-epoch/)
> - [Baeldung — Epoch vs Batch vs Mini-batch](https://www.baeldung.com/cs/epoch-vs-batch-vs-mini-batch)

📺 **คลิปแนะนำ:** ค้น *"epoch vs batch vs iteration"* บน YouTube — channel แนะนำ: [StatQuest](https://www.youtube.com/@statquest)

---

## 5.4 Loss Function — ตัววัดความผิดพลาด

Loss = **ตัวเลขที่บอกว่าโมเดล "ผิด" แค่ไหน** ยิ่ง loss ต่ำ = โมเดลยิ่งแม่น

### Loss ของ YOLO11 ประกอบด้วย 3 ส่วน

`Total loss = Box loss (CIoU) + Classification loss (BCE) + DFL loss`

| ส่วน | วัดอะไร |
|---|---|
| **Box loss (CIoU)** | ตำแหน่ง/ขนาดกล่อง — คำนวณจาก Complete IoU ระหว่างกล่องทำนายกับเฉลย |
| **Classification loss (BCE)** | Class ที่ทำนาย (cat/dog/...) — Binary Cross-Entropy ต่อ class |
| **DFL (Distribution Focal Loss)** | คุณภาพการ regress ขอบกล่องในรูปแบบ probability distribution |

> 💡 YOLO11 เป็น **anchor-free** จึงไม่มี "objectness loss" แบบ YOLOv3/v5 — ใช้ DFL แทนสำหรับ box quality (อ้างอิง [Ultralytics docs — Loss functions](https://docs.ultralytics.com/reference/utils/loss/))

ระหว่างการเทรน Ultralytics จะ print loss ออกมาให้ดูแบบนี้

```
Epoch    GPU_mem  box_loss  cls_loss  dfl_loss  Instances  Size
1/50      2.3G    1.234     2.456     1.123     27         640
2/50      2.3G    1.156     2.234     1.098     31         640
...
50/50     2.3G    0.523     0.612     0.445     30         640
                  ▼         ▼         ▼
              ค่าน้อยลง = โมเดลดีขึ้น
```

> 💡 **สิ่งที่ต้องดู:** Loss ควรลดลงเรื่อยๆ ตาม epochs ถ้านิ่งหรือเพิ่มขึ้น = มีปัญหา (จะเรียนในบทที่ 9)

---

## 5.5 Learning Rate — ความเร็วในการเรียนรู้

**Learning rate (lr)** = ขนาดของก้าวที่โมเดลใช้ปรับ weight แต่ละครั้ง

**สูตร:** `weight_ใหม่ = weight_เดิม − lr × gradient`

โดย **gradient** คือ *"ทิศทางและขนาดที่ loss จะเพิ่มขึ้น ถ้าเราขยับ weight ไปทางนั้น"* — เราจึงเดินไปทาง **ตรงข้าม** (เครื่องหมายลบในสูตร) เพื่อให้ loss **ลดลง** ทุกๆ step

> 💡 **ไม่ต้องคำนวณ gradient เอง** — PyTorch ทำให้อัตโนมัติผ่าน autograd ส่วนรายละเอียดเชิง calculus (chain rule, partial derivative) ดูได้ที่ [3Blue1Brown channel](https://www.youtube.com/@3blue1brown) ตอน *"Backpropagation calculus"*

| Learning rate | ผลที่ได้ |
|---|---|
| **สูงเกินไป** | ก้าวกระโดด — โมเดล diverge ไม่ลงตัว |
| **ต่ำเกินไป** | เดินช้ามาก — ใช้เวลาเทรนนาน |
| **พอดี** ✅ | ค่อยๆ เข้าใกล้ optimum |

**ภาพรวมของ loss curve ตามค่า lr:**

| lr | พฤติกรรมของ loss |
|---|---|
| ❌ สูงเกินไป | กระโดด ↗↘↗↘ — ไม่ converge |
| ❌ ต่ำเกินไป | ลงช้ามาก — ใช้เวลาเทรนนาน |
| ✅ พอดี | ลดลงเรียบๆ → เข้าใกล้ optimum |

ค่า default ของ Ultralytics: `lr0 = 0.01` พร้อม **warmup** 3 epochs แรก (ค่อยๆ เพิ่มจาก 0)

> 📚 **Reference:** Jeremy Jordan — [Setting the learning rate of your neural network](https://www.jeremyjordan.me/nn-learning-rate/)

---

## 5.6 ภาพรวม Pipeline ของ YOLO Training

![YOLO training pipeline](images/slide-14.png)

```mermaid
flowchart LR
    A["<b>DATA ACQUISITION</b><br/>• images<br/>• CSV<br/>• sensors"]
    B["<b>DATA PREPARATION</b><br/>• split train/val/test<br/>• cleaning<br/>• labeling<br/>• augmentation"]
    C["<b>MODEL TRAINING</b><br/>• choose architecture<br/>• set hyperparameters<br/>• save checkpoints"]
    D["<b>EVALUATION</b><br/>• accuracy<br/>• precision / recall<br/>• F1 / mAP"]
    A --> B --> C --> D
```

| Stage | อยู่ในบท |
|---|---|
| Data Acquisition + Preparation | บท 6 |
| Model Training | บท 7 |
| Evaluation | บท 8 |

ในบทถัดไปเราจะลงมือ **เตรียมข้อมูลด้วย Roboflow** — เป็นขั้นที่สำคัญที่สุด เพราะ *"Garbage in, garbage out"*

---

## 🎓 สรุปบทนี้ (TL;DR)

1. **Neural Network** = ชั้นของ neuron เชื่อมกัน — input → hidden(s) → output
2. **CNN** = NN พิเศษสำหรับรูปภาพ — สกัด feature เป็นชั้นๆ
3. **YOLO เรียนรู้ผ่านวงจร 5 ขั้น:** Input → Predict → Loss → Backprop → Update
4. **Batch** = กลุ่มย่อยของ data ใน 1 step | **Epoch** = วน data ครบ 1 รอบ
5. **Loss** ลดลง = โมเดลดีขึ้น | **Learning rate** = ขนาดก้าวการปรับ weight
6. ทั้งหมดนี้เป็น "engine" ที่ขับเคลื่อนการ training — ไม่ต้องเขียนเอง Ultralytics จัดการให้

---

## 📚 อ่านต่อ

- 📺 [3Blue1Brown — Neural Networks Series](https://www.3blue1brown.com/topics/neural-networks) ← **ห้ามพลาด**
- 📚 Stanford CS231n notes — [cs231n.github.io](https://cs231n.github.io/)
- 📚 Michael Nielsen — *Neural Networks and Deep Learning* (free book) [neuralnetworksanddeeplearning.com](http://neuralnetworksanddeeplearning.com/)
- 📺 [StatQuest channel](https://www.youtube.com/@statquest) — playlist เกี่ยวกับ Neural Networks อธิบายดี
- 📚 *Deep Learning* book by Goodfellow, Bengio, Courville — [deeplearningbook.org](https://www.deeplearningbook.org/)

---

| | |
|---|---|
| ⬅️ ก่อนหน้า | [บทที่ 4 — 🧪 Lab: Pre-trained YOLO](04-pretrained-yolo-lab.md) |
| ➡️ ถัดไป | [บทที่ 6 — เตรียมข้อมูลด้วย Roboflow](06-data-preparation-roboflow.md) |
