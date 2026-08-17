# 🧬 IVF Embryo Quality Predictor

<div align="center">

# 🧬 IVF Embryo Quality Predictor

### 🧠 Deep Learning • Computer Vision • CNN • TensorFlow • Keras

<br>

![Python](https://img.shields.io/badge/PYTHON-3.x-3776AB?style=for-the-badge\&logo=python\&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TENSORFLOW-2.x-FF6F00?style=for-the-badge\&logo=tensorflow\&logoColor=white)
![Keras](https://img.shields.io/badge/KERAS-DEEP%20LEARNING-D00000?style=for-the-badge\&logo=keras\&logoColor=white)
![Streamlit](https://img.shields.io/badge/STREAMLIT-DEPLOYMENT-FF4B4B?style=for-the-badge\&logo=streamlit\&logoColor=white)

<br>

![NumPy](https://img.shields.io/badge/NUMPY-NUMERICAL%20COMPUTING-013243?style=for-the-badge\&logo=numpy\&logoColor=white)
![Pillow](https://img.shields.io/badge/PILLOW-IMAGE%20PROCESSING-3776AB?style=for-the-badge)
![Kaggle](https://img.shields.io/badge/KAGGLE-MODEL%20SOURCE-20BEFF?style=for-the-badge\&logo=kaggle\&logoColor=white)

<br><br>

---

### 🔬 AI-Powered Embryo Image Classification

**A Deep Learning application that analyzes embryo images using a pretrained CNN model and generates an automated embryo-quality prediction.**

<br>

**Computer Vision → Image Processing → CNN Inference → Prediction → Interactive Web Application**

---

</div>

---

# 🧬 Project Overview

**IVF Embryo Quality Predictor** is a Deep Learning and Computer Vision project that explores the use of **Convolutional Neural Networks (CNNs)** for automated embryo image classification.

The system accepts an embryo image, performs standardized preprocessing, passes the processed image through a pretrained TensorFlow/Keras model, and presents the resulting prediction through an interactive **Streamlit** application.

> **Built as an AI/ML research and educational prototype exploring medical image classification.**

---

# 🎯 What This Project Does

```text
                  🧬 EMBRYO IMAGE
                         │
                         ▼
                ┌─────────────────┐
                │  Image Upload   │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │ RGB Conversion  │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │ Resize 224×224  │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │ Normalize /255  │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │   CNN MODEL     │
                │   🧠 TensorFlow │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │   Prediction    │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │ Streamlit UI    │
                └─────────────────┘
```

---

# ⚡ Core Capabilities

<div align="center">

|   🧠 Deep Learning  | 🖼️ Computer Vision |     🌐 Deployment     |
| :-----------------: | :-----------------: | :-------------------: |
| CNN-based inference | Image preprocessing | Streamlit application |
|   TensorFlow/Keras  |    RGB conversion   |     Interactive UI    |
|   Pretrained model  |   224×224 resizing  |  Real-time prediction |

</div>

---

# 🏗️ System Architecture

```mermaid
flowchart TB

    USER["👤 USER"]

    UPLOAD["📤 Upload Embryo Image"]

    PREPROCESS["⚙️ IMAGE PREPROCESSING"]

    RGB["🎨 RGB Conversion"]
    RESIZE["📐 Resize to 224 × 224"]
    ARRAY["🔢 NumPy Conversion"]
    NORMALIZE["⚖️ Normalize Pixel Values"]
    BATCH["📦 Add Batch Dimension"]

    MODEL["🧠 PRETRAINED CNN MODEL"]

    TF["TensorFlow / Keras"]
    INFERENCE["Model Inference"]

    OUTPUT["📊 PREDICTION"]

    STREAMLIT["🌐 STREAMLIT INTERFACE"]

    USER --> UPLOAD
    UPLOAD --> PREPROCESS

    PREPROCESS --> RGB
    RGB --> RESIZE
    RESIZE --> ARRAY
    ARRAY --> NORMALIZE
    NORMALIZE --> BATCH

    BATCH --> MODEL
    MODEL --> TF
    TF --> INFERENCE
    INFERENCE --> OUTPUT
    OUTPUT --> STREAMLIT
```

---

# 🔬 Deep Learning Pipeline

### End-to-End Processing

```mermaid
flowchart LR

    A["🧬 Input Image"]
    B["🖼️ PIL"]
    C["224×224"]
    D["RGB"]
    E["NumPy"]
    F["Normalize"]
    G["CNN"]
    H["Prediction"]
    I["📊 Result"]

    A --> B --> C --> D --> E --> F --> G --> H --> I
```

---

# 🧠 Model Architecture

The project uses a **pretrained TensorFlow/Keras model** for embryo image inference.

The model is loaded dynamically and used directly for prediction.

```python
model = tf.keras.models.load_model(model_file)
```

The inference pipeline receives an image tensor with the expected spatial dimensions:

```text
Input
 │
 ├── Height: 224
 ├── Width : 224
 └── Channels: 3
        │
        ▼
   CNN MODEL
        │
        ▼
 Prediction Tensor
```

### Model Input

| Parameter        | Value              |
| ---------------- | ------------------ |
| Image Height     | `224 px`           |
| Image Width      | `224 px`           |
| Color Channels   | `3 — RGB`          |
| Pixel Range      | `0 – 255`          |
| Normalized Range | `0 – 1`            |
| Framework        | TensorFlow / Keras |

> The notebook does not expose the complete layer-by-layer architecture or original training metrics. Therefore, this README intentionally does not invent CNN layer counts, parameter counts, accuracy, or dataset statistics.

---

# 🖼️ Image Processing

Every uploaded image passes through a standardized preprocessing pipeline.

### Step 01 — Image Upload

Supported formats:

```text
JPG
JPEG
PNG
```

### Step 02 — RGB Conversion

```python
image = Image.open(uploaded_file).convert("RGB")
```

### Step 03 — Image Resizing

```python
img_resized = image.resize((224, 224))
```

### Step 04 — NumPy Conversion

```python
img_array = np.asarray(img_resized)
```

### Step 05 — Batch Creation

```python
img_array = np.expand_dims(img_array, axis=0)
```

### Step 06 — Normalization

```python
img_array = img_array / 255.0
```

---

# 📊 Prediction Engine

Once preprocessing is complete, the image is passed to the CNN.

```python
predictions = model.predict(img_array)
```

The current application interprets the prediction using a demonstration threshold:

```mermaid
flowchart TD

    A["🧠 CNN Output"] --> B["Prediction Score"]

    B --> C{"Score > 0.5?"}

    C -->|"YES"| D["🟢 High Quality"]
    C -->|"NO"| E["🟡 Moderate Quality"]

    D --> F["📱 Display Result"]
    E --> F
```

### ⚠️ Threshold Note

The `0.5` threshold is part of the **current application logic**. It should not be interpreted as a clinically validated threshold.

---

# 🌐 Streamlit Application

The project provides an interactive web interface using **Streamlit**.

### Application Flow

```text
┌────────────────────────────────────────────┐
│       🧬 IVF EMBRYO QUALITY PREDICTOR      │
├────────────────────────────────────────────┤
│                                            │
│        Upload an embryo image              │
│                                            │
│              📤 Upload                     │
│                                            │
│                 ↓                          │
│                                            │
│          🖼️ Image Preview                  │
│                                            │
│                 ↓                          │
│                                            │
│          🧠 CNN Analysis                   │
│                                            │
│                 ↓                          │
│                                            │
│          📊 Prediction                     │
│                                            │
└────────────────────────────────────────────┘
```

---

# 🛠️ Technology Stack

<div align="center">

### 🧠 Artificial Intelligence

![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square\&logo=tensorflow\&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square\&logo=keras\&logoColor=white)

### 👁️ Computer Vision

![Pillow](https://img.shields.io/badge/Pillow-Image%20Processing-3776AB?style=flat-square)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square\&logo=numpy\&logoColor=white)

### 🌐 Application

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square\&logo=streamlit\&logoColor=white)

### 🐍 Programming

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square\&logo=python\&logoColor=white)

</div>

---

# 📂 Repository Structure

```text
IVF-Embryo-Quality-Predictor/
│
├── 📓 IVF_Embryo_Quality_CNN.ipynb
│
├── 🐍 app.py
│
├── 🧠 models/
│   └── ivf_embryo_model.h5
│
├── 🖼️ assets/
│   ├── workflow.png
│   ├── architecture.png
│   └── application.png
│
├── 📄 requirements.txt
│
├── 📜 LICENSE
│
└── 📖 README.md
```

---

# 🚀 Getting Started

## 1. Clone

```bash
git clone https://github.com/YOUR_USERNAME/IVF-Embryo-Quality-Predictor.git
```

```bash
cd IVF-Embryo-Quality-Predictor
```

---

## 2. Create Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install tensorflow streamlit pillow numpy kagglehub
```

Or:

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Application

```bash
streamlit run app.py
```

Then open the Streamlit URL displayed in your terminal.

---

# 🔄 Complete Workflow

```mermaid
sequenceDiagram

    participant U as 👤 User
    participant S as 🌐 Streamlit
    participant P as ⚙️ Preprocessor
    participant M as 🧠 CNN
    participant R as 📊 Result

    U->>S: Upload embryo image
    S->>P: Send image
    P->>P: RGB conversion
    P->>P: Resize 224×224
    P->>P: Normalize pixels
    P->>M: Send processed tensor
    M->>M: CNN inference
    M->>R: Return prediction
    R->>S: Display result
    S->>U: Show prediction
```

---

# 📈 Future Development

The project can be extended into a significantly more advanced medical-AI research platform.

### 🧠 Model Enhancement

* [ ] Train a custom CNN
* [ ] Compare transfer-learning architectures
* [ ] Hyperparameter optimization
* [ ] Cross-validation
* [ ] Data augmentation
* [ ] Class balancing
* [ ] Model calibration

### 📊 Evaluation

* [ ] Accuracy
* [ ] Precision
* [ ] Recall
* [ ] F1 Score
* [ ] ROC-AUC
* [ ] Confusion Matrix
* [ ] Precision-Recall Curve

### 🔍 Explainable AI

```mermaid
flowchart LR

    A["🧬 Embryo Image"]
    B["🧠 CNN"]
    C["🔥 Grad-CAM"]
    D["👁️ Attention Heatmap"]
    E["📊 Explainable Prediction"]

    A --> B --> C --> D --> E
```

Future versions could incorporate **Grad-CAM or similar explainability techniques** to visualize image regions influencing model predictions.

### 🌐 Product Improvements

* [ ] Professional dashboard
* [ ] Prediction confidence visualization
* [ ] Image history
* [ ] Batch prediction
* [ ] Downloadable reports
* [ ] Model monitoring
* [ ] Cloud deployment
* [ ] REST API
* [ ] Authentication

---

# 🔐 Security

### ⚠️ IMPORTANT

Do **not** upload API keys, authentication tokens, passwords, or private credentials to GitHub.

The development notebook contains an `ngrok` authentication token. **Revoke/rotate that token before publishing the notebook publicly.**

Use environment variables instead:

```python
import os

NGROK_AUTH_TOKEN = os.getenv("NGROK_AUTH_TOKEN")
```

And add sensitive files to `.gitignore`:

```text
.env
*.key
secrets/
```

---

# ⚕️ Responsible AI

This project is an **educational and research-oriented prototype**.

It is **not a medical diagnostic system** and should not be used independently for clinical decision-making.

Embryo assessment involves complex biological, laboratory, and clinical factors. A model prediction should therefore be considered an **experimental AI output**, not a diagnosis or medical recommendation.

---

# 🚧 Current Status

<div align="center">

| Component             | Status |
| --------------------- | :----: |
| Image Upload          |    ✅   |
| Image Preprocessing   |    ✅   |
| CNN Inference         |    ✅   |
| Streamlit Interface   |    ✅   |
| Prediction Logic      |    ✅   |
| Explainable AI        |   🔜   |
| Advanced Metrics      |   🔜   |
| Custom Model Training |   🔜   |
| Production Deployment |   🔜   |

</div>

---

# 🌟 Why This Project?

Medical imaging is one of the most interesting intersections of:

**Artificial Intelligence + Computer Vision + Biology**

This project explores that intersection by converting visual biological information into a machine-learning prediction pipeline.

```text
        🧬 BIOLOGY
            │
            ▼
     🖼️ MEDICAL IMAGE
            │
            ▼
    👁️ COMPUTER VISION
            │
            ▼
      🧠 DEEP LEARNING
            │
            ▼
       📊 PREDICTION
            │
            ▼
      🔬 AI RESEARCH
```

---

# 📌 Project Summary

> **IVF Embryo Quality Predictor** demonstrates an end-to-end Deep Learning workflow for embryo image classification — from image preprocessing and CNN inference to an interactive Streamlit application.

### The pipeline:

**Upload → Preprocess → CNN → Predict → Display**

---

# 👨‍💻 Author

<div align="center">

## **Aravind**

### AI & Data Science Student

**Artificial Intelligence • Deep Learning • Computer Vision • Data Science**

<br>

[![GitHub](https://img.shields.io/badge/GitHub-AravindInish-181717?style=for-the-badge\&logo=github)](https://github.com/AravindInish)

<br><br>

### 🚀 Build. Experiment. Learn. Ship.

</div>

---

<div align="center">

### 🧬 IVF Embryo Quality Predictor

**Deep Learning × Computer Vision × Medical AI**

<br>

⭐ **If you found this project interesting, consider starring the repository.**

</div>
