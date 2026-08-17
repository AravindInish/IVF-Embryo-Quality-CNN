<div align="center">

# 🧬 IVF EMBRYO QUALITY PREDICTOR

### `Deep Learning` · `Computer Vision` · `CNN` · `TensorFlow` · `Keras`

<br>

<img src="https://img.shields.io/badge/AI-Medical%20Computer%20Vision-00C896?style=for-the-badge&logo=googlebard&logoColor=white">
<img src="https://img.shields.io/badge/Deep%20Learning-CNN-8A2BE2?style=for-the-badge&logo=tensorflow&logoColor=white">
<img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white">
<img src="https://img.shields.io/badge/Keras-Neural%20Network-D00000?style=for-the-badge&logo=keras&logoColor=white">

<br>

<img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white">
<img src="https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white">
<img src="https://img.shields.io/badge/NumPy-Image%20Processing-013243?style=for-the-badge&logo=numpy&logoColor=white">
<img src="https://img.shields.io/badge/Pillow-Computer%20Vision-3776AB?style=for-the-badge">

<br><br>

---

## 🔬 AI-POWERED EMBRYO IMAGE ANALYSIS

### Turning biological images into computational predictions.

**Upload an embryo image → preprocess it → pass it through a CNN → generate a quality prediction → visualize the result through Streamlit.**

<br>

> 🧬 **A Deep Learning prototype exploring Computer Vision for IVF embryo image classification.**

<br>

</div>

---

# 🧠 PROJECT AT A GLANCE

<table>
<tr>
<td width="50%">

### 🎯 Objective

Build an AI-powered image classification pipeline capable of analyzing embryo images using a pretrained CNN model.

</td>

<td width="50%">

### ⚡ Approach

Use standardized image preprocessing followed by TensorFlow/Keras inference and an interactive Streamlit interface.

</td>
</tr>

<tr>
<td>

### 🖼️ Input

Embryo images in:

`JPG` · `JPEG` · `PNG`

</td>

<td>

### 📊 Output

A model prediction value interpreted by the current application using a demonstration threshold.

</td>
</tr>
</table>

---

# 🌌 THE IDEA

<div align="center">

```text
                 🧬 BIOLOGICAL IMAGE
                         │
                         ▼
                ┌─────────────────┐
                │ COMPUTER VISION │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │ DEEP LEARNING   │
                │      CNN        │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │   PREDICTION    │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │ AI APPLICATION   │
                │   STREAMLIT      │
                └─────────────────┘
```

### **Image → Intelligence → Prediction**

</div>

---

# 🚀 KEY FEATURES

<div align="center">

|       🧬      |        🧠        |          🖼️         |          ⚡         |        🌐        |
| :-----------: | :--------------: | :------------------: | :----------------: | :--------------: |
| **IVF Focus** |   **CNN Model**  | **Image Processing** | **Fast Inference** | **Streamlit UI** |
| Embryo Images | TensorFlow/Keras |      224×224 RGB     |    Cached Model    |  Interactive App |

</div>

---

# 🏗️ SYSTEM ARCHITECTURE

```mermaid
flowchart TB

    U["👤 USER"]

    I["📤 EMBRYO IMAGE"]

    P["⚙️ PREPROCESSING"]

    P1["🎨 RGB Conversion"]
    P2["📐 Resize 224 × 224"]
    P3["🔢 NumPy Array"]
    P4["⚖️ Normalize / 255"]
    P5["📦 Add Batch Dimension"]

    AI["🧠 CNN MODEL"]

    T["TensorFlow / Keras"]
    INF["⚡ Inference"]

    OUT["📊 PREDICTION"]

    APP["🌐 STREAMLIT APPLICATION"]

    U --> I
    I --> P

    P --> P1
    P1 --> P2
    P2 --> P3
    P3 --> P4
    P4 --> P5

    P5 --> AI
    AI --> T
    T --> INF
    INF --> OUT
    OUT --> APP
```

---

# 🔥 END-TO-END AI PIPELINE

<div align="center">

```text
┌───────────────┐
│ 🧬 IMAGE      │
│     INPUT     │
└───────┬───────┘
        │
        ▼
┌───────────────┐
│ 🎨 RGB        │
│ CONVERSION    │
└───────┬───────┘
        │
        ▼
┌───────────────┐
│ 📐 RESIZE     │
│  224 × 224    │
└───────┬───────┘
        │
        ▼
┌───────────────┐
│ 🔢 NUMPY      │
│ CONVERSION    │
└───────┬───────┘
        │
        ▼
┌───────────────┐
│ ⚖️ NORMALIZE  │
│    /255       │
└───────┬───────┘
        │
        ▼
┌───────────────┐
│ 🧠 CNN        │
│   INFERENCE   │
└───────┬───────┘
        │
        ▼
┌───────────────┐
│ 📊 PREDICTION │
└───────┬───────┘
        │
        ▼
┌───────────────┐
│ 🌐 STREAMLIT  │
│    RESULT     │
└───────────────┘
```

</div>

---

# 🧬 HOW THE MODEL WORKS

The application downloads the pretrained model through **KaggleHub** and loads it using TensorFlow/Keras.

```python
path = kagglehub.model_download(
    "meenalsinha/ivf-embryo-quality-cnn/tensorFlow2/default/1"
)

model = tf.keras.models.load_model(
    path + "/ivf_embryo_model.h5"
)
```

### Model Flow

```mermaid
flowchart LR

    A["KaggleHub"] --> B["ivf_embryo_model.h5"]
    B --> C["TensorFlow / Keras"]
    C --> D["Loaded CNN"]
    D --> E["Image Inference"]
    E --> F["Prediction Tensor"]
```

---

# 🖼️ IMAGE PREPROCESSING

Every uploaded image follows the same preprocessing pipeline.

### 01 — RGB Conversion

```python
image = Image.open(uploaded_file).convert("RGB")
```

### 02 — Resize

```python
img_resized = image.resize((224, 224))
```

### 03 — NumPy Conversion

```python
img_array = np.asarray(img_resized)
```

### 04 — Batch Dimension

```python
img_array = np.expand_dims(img_array, axis=0)
```

### 05 — Normalization

```python
img_array = img_array / 255.0
```

---

# 📐 MODEL INPUT SPECIFICATION

<div align="center">

| Parameter        | Specification      |
| ---------------- | ------------------ |
| 🖼️ Input Type   | Image              |
| 📏 Resolution    | `224 × 224`        |
| 🎨 Channels      | `3 — RGB`          |
| 🔢 Data Format   | NumPy Array        |
| ⚖️ Normalization | `/255.0`           |
| 📦 Batch         | `1`                |
| 🧠 Framework     | TensorFlow / Keras |

</div>

---

# 🧠 INFERENCE ENGINE

After preprocessing, the image is passed into the model:

```python
predictions = model.predict(img_array)
```

The application then accesses:

```python
predictions[0][0]
```

and applies its current demonstration interpretation.

```mermaid
flowchart TD

    A["🧠 CNN"]
    B["Prediction Value"]
    C{"Value > 0.5?"}

    D["🟢 HIGH QUALITY"]
    E["🔵 MODERATE QUALITY"]

    A --> B
    B --> C
    C -->|YES| D
    C -->|NO| E

```

> **Important:** `0.5` is an arbitrary demonstration threshold in the current application code, not a clinically validated cutoff.

---

# 🌐 STREAMLIT APPLICATION

The project wraps the model inside an interactive Streamlit application.

### User Experience

```text
              🌐 STREAMLIT
                   │
                   ▼
        ┌────────────────────┐
        │ Upload Image 📤    │
        └─────────┬──────────┘
                  │
                  ▼
        ┌────────────────────┐
        │ Image Preview 🖼️   │
        └─────────┬──────────┘
                  │
                  ▼
        ┌────────────────────┐
        │ AI Processing 🤖   │
        └─────────┬──────────┘
                  │
                  ▼
        ┌────────────────────┐
        │ CNN Prediction 🧠  │
        └─────────┬──────────┘
                  │
                  ▼
        ┌────────────────────┐
        │ Result Display 📊  │
        └────────────────────┘
```

---

# 🎨 VISUAL APPLICATION CONCEPT

```text
╔══════════════════════════════════════════════════╗
║                                                  ║
║        🧬 IVF EMBRYO QUALITY PREDICTOR           ║
║                                                  ║
║     Deep Learning × Computer Vision             ║
║                                                  ║
╠══════════════════════════════════════════════════╣
║                                                  ║
║   📤 UPLOAD EMBRYO IMAGE                         ║
║                                                  ║
║        ┌──────────────────────────┐              ║
║        │                          │              ║
║        │     🧬 EMBRYO IMAGE      │              ║
║        │                          │              ║
║        └──────────────────────────┘              ║
║                                                  ║
║                 ↓                                ║
║                                                  ║
║            🤖 ANALYZING...                       ║
║                                                  ║
║                 ↓                                ║
║                                                  ║
║       ┌──────────────────────────┐               ║
║       │   📊 PREDICTION RESULT   │               ║
║       │                          │               ║
║       │    🟢 HIGH QUALITY       │               ║
║       └──────────────────────────┘               ║
║                                                  ║
╚══════════════════════════════════════════════════╝
```

---

# 🛠️ TECHNOLOGY ECOSYSTEM

<div align="center">

### 🧠 AI / DEEP LEARNING

`TensorFlow` · `Keras`

### 👁️ COMPUTER VISION

`Pillow` · `NumPy`

### 🌐 APPLICATION

`Streamlit`

### 📦 MODEL SOURCE

`KaggleHub`

### 🐍 LANGUAGE

`Python`

</div>

---

# 📁 PROJECT STRUCTURE

```text
🧬 IVF-Embryo-Quality-Predictor
│
├── 📓 IVF_Embryo_Quality_CNN.ipynb
│
├── 🐍 app.py
│
├── 🧠 models/
│   └── ivf_embryo_model.h5
│
├── 🎨 assets/
│   ├── hero.png
│   ├── workflow.png
│   ├── architecture.png
│   └── demo.png
│
├── 📄 requirements.txt
│
├── 🚫 .gitignore
│
├── 📜 LICENSE
│
└── 📖 README.md
```

---

# ⚡ QUICK START

### Clone

```bash
git clone https://github.com/YOUR_USERNAME/IVF-Embryo-Quality-Predictor.git
cd IVF-Embryo-Quality-Predictor
```

### Install

```bash
pip install tensorflow streamlit pillow numpy kagglehub
```

### Launch

```bash
streamlit run app.py
```

---

# 🔄 COMPLETE SYSTEM FLOW

```mermaid
sequenceDiagram

    actor User

    participant UI as 🌐 Streamlit
    participant Prep as ⚙️ Preprocessor
    participant CNN as 🧠 CNN Model
    participant Output as 📊 Prediction

    User->>UI: Upload embryo image

    UI->>Prep: Send image

    Prep->>Prep: Convert RGB
    Prep->>Prep: Resize 224×224
    Prep->>Prep: Convert to NumPy
    Prep->>Prep: Normalize /255

    Prep->>CNN: Processed image tensor

    CNN->>CNN: Neural network inference

    CNN->>Output: Prediction value

    Output->>UI: Display result

    UI->>User: Prediction
```

---

# 📊 CURRENT PROJECT STATUS

<div align="center">

| Component                | Status |
| :----------------------- | :----: |
| 🧬 Embryo Image Input    |    ✅   |
| 🖼️ Image Preprocessing  |    ✅   |
| 🧠 Pretrained CNN        |    ✅   |
| ⚡ Model Inference        |    ✅   |
| 🌐 Streamlit Application |    ✅   |
| 📊 Prediction Display    |    ✅   |
| 🔥 Explainable AI        |   🔜   |
| 📈 Advanced Evaluation   |   🔜   |
| 🧪 Custom Training       |   🔜   |
| 🚀 Production Deployment |   🔜   |

</div>

---

# 🔮 ROADMAP

```mermaid
timeline

    title IVF AI Development Roadmap

    Current : CNN Inference
            : Image Preprocessing
            : Streamlit Application

    Next : Model Evaluation
         : Confusion Matrix
         : Precision / Recall
         : ROC-AUC

    Future : Transfer Learning
           : Data Augmentation
           : Explainable AI
           : Grad-CAM

    Advanced : Model Monitoring
             : API Deployment
             : Cloud Infrastructure
             : Production Research
```

---

# 🔥 FUTURE AI ENHANCEMENTS

### 🧠 Better Models

* Transfer Learning
* Custom CNN architectures
* EfficientNet experiments
* ResNet experiments
* Hyperparameter optimization

### 📊 Better Evaluation

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC
* Confusion Matrix

### 👁️ Explainable AI

```text
       🧬 EMBRYO IMAGE
              │
              ▼
          🧠 CNN
              │
              ▼
          🔥 Grad-CAM
              │
              ▼
      👁️ ATTENTION MAP
              │
              ▼
     📊 EXPLAINABLE OUTPUT
```

### 🌐 Better Product

* Professional dashboard
* Confidence visualization
* Batch image analysis
* Prediction history
* Downloadable reports
* REST API
* Cloud deployment

---

# ⚕️ RESPONSIBLE AI

<div align="center">

### ⚠️ RESEARCH & EDUCATIONAL USE ONLY

</div>

This project is an **AI/Deep Learning prototype** developed for experimentation and educational purposes.

It should **not** be treated as a medical diagnostic system and should not independently guide clinical decisions.

Real-world IVF embryo assessment requires qualified professionals, laboratory expertise, validated clinical protocols, and appropriate medical context.

---

# 🔐 SECURITY CHECKLIST

Before publishing this repository:

```text
✅ Remove API keys
✅ Remove authentication tokens
✅ Check notebook outputs
✅ Add .env to .gitignore
✅ Rotate exposed credentials
✅ Review Git history
```

### 🚨 Important

The development notebook contains an `ngrok` authentication token.

**That token should be revoked/rotated before the notebook is published publicly.**

Use environment variables instead:

```python
import os

NGROK_AUTH_TOKEN = os.getenv("NGROK_AUTH_TOKEN")
```

---

# 🧪 RESEARCH DIRECTION

The project can evolve from a simple classifier into a broader **AI-assisted embryo analysis research platform**.

```text
                  IVF IMAGE
                     │
                     ▼
             👁️ COMPUTER VISION
                     │
                     ▼
                🧠 CNN MODEL
                     │
          ┌──────────┼──────────┐
          ▼          ▼          ▼
       QUALITY    FEATURES   EXPLAINABILITY
          │          │          │
          └──────────┼──────────┘
                     ▼
              📊 AI ANALYSIS
                     │
                     ▼
              🔬 RESEARCH TOOL
```

---

# 💡 WHY THIS PROJECT MATTERS

Medical imaging contains enormous amounts of visual information.

Deep Learning provides a way to transform:

> **Pixels → Features → Patterns → Predictions**

This project demonstrates that pipeline in the context of **embryo image analysis**.

---

# 👨‍💻 AUTHOR

<div align="center">

## **ARAVIND**

### AI & Data Science

`Artificial Intelligence` · `Deep Learning` · `Computer Vision` · `Data Science`

<br>

<a href="https://github.com/AravindInish">
<img src="https://img.shields.io/badge/GitHub-AravindInish-181717?style=for-the-badge&logo=github">
</a>

<br><br>

### ⚡ BUILD · EXPERIMENT · LEARN · SHIP

</div>

---

<div align="center">

# 🧬 IVF EMBRYO QUALITY PREDICTOR

### **Deep Learning × Computer Vision × Medical AI**

<br>

⭐ **Star the repository if you find the project interesting.**

<br>

`Made with Python • TensorFlow • Keras • Streamlit`

</div>
