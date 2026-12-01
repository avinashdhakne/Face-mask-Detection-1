<div align="center">

# 😷 Real-Time Face Mask Detection

### Deep learning that checks, live from a webcam, whether people are wearing a face mask

*A Convolutional Neural Network, trained on 10,000 images, combined with OpenCV face detection and delivered through a Flask + PHP web application.*

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Haar%20Cascade-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Flask](https://img.shields.io/badge/Flask-Video%20Streaming-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![PHP](https://img.shields.io/badge/PHP-MySQL-777BB4?logo=php&logoColor=white)](https://www.php.net/)
[![Bootstrap](https://img.shields.io/badge/Bootstrap-5-7952B3?logo=bootstrap&logoColor=white)](https://getbootstrap.com/)
[![Accuracy](https://img.shields.io/badge/Validation%20Accuracy-~99%25-brightgreen)](#-results)

[Why this project](#-why-this-project) •
[How it works](#-how-it-works) •
[Model](#-the-model) •
[Results](#-results) •
[Getting started](#-getting-started) •
[Team](#-team)

</div>

---

## 🌍 Why this project

COVID-19 spreads through droplets released when an infected person coughs, sneezes, speaks or breathes. Wearing a mask is one of the simplest and most effective ways to reduce that spread, but **checking that everyone in a public space is actually wearing one is hard to do by hand.**

This project automates that check. A camera watches a space, every face in the frame is found, and a deep-learning model decides in real time whether the person is wearing a mask:

> 🟩 **Green box** → mask detected  🟥 **Red box** → no mask

### Who it's for

| Setting | How it helps |
|---|---|
| 🏥 **Hospitals and clinics** | Screen visitors at entrances without extra staff |
| 🏢 **Offices and campuses** | Contact-free mask compliance at reception or gates |
| ✈️ **Airports and stations** | Monitor busy crowds continuously |
| 🛒 **Shops and malls** | Support local public-health guidelines |
| 🏛️ **Local authorities** | Watch public areas to protect public safety |

## ✨ Features

- **Real-time detection** on a live webcam feed, frame by frame.
- **Two-stage pipeline**: classical computer vision (Haar Cascade) *finds* the faces, then a CNN *classifies* each one.
- **Handles several faces**: every face found in the frame gets its own labelled box.
- **Watch it in a browser**: Flask streams the annotated video as MJPEG, so any browser can play it.
- **Full web experience**: an animated landing page, user login and registration (PHP + MySQL), a team page and a contact page.
- **Desktop mode**: a standalone OpenCV window for quick local testing without a web server.
- **Reproducible training**: the full training notebook runs on Google Colab.

## 🧠 How it works

<div align="center">
  <img src="Image2.png" alt="Project flow: the webcam captures frames, OpenCV detects faces, the CNN model classifies each face, and the output shows a labelled box around the face" width="720">
</div>

```mermaid
flowchart LR
    A[📷 Webcam frame] --> B[OpenCV Haar Cascade<br/>face detection]
    B -->|each face| C[Crop & resize<br/>to 150×150]
    C --> D[CNN classifier<br/>sigmoid output]
    D -->|mask| E[🟩 Green box + label]
    D -->|no mask| F[🟥 Red box + label]
    E --> G[JPEG encode]
    F --> G
    G --> H[🌐 Browser via Flask<br/>MJPEG stream]
```

### Application architecture

The project is made of **two cooperating web servers**:

```mermaid
flowchart TB
    subgraph PHP["PHP site · Apache (XAMPP) · localhost/EDI"]
        P1[index.php<br/>Animated landing page]
        P2[Login / Register<br/>PHP sessions]
        P3[Join Our Team]
        P4[Contact Us]
        DB[(MySQL<br/>login_register.users)]
        P2 <--> DB
    end

    subgraph FLASK["Flask app · 127.0.0.1:5000"]
        F1["/ → main.html<br/>live detection page"]
        F2["/video → MJPEG stream"]
        F3[camera.py<br/>OpenCV + Keras model]
        F1 --> F2 --> F3
    end

    U((👤 User)) --> P1
    P1 -- "Let's Start" --> F1
    P1 --> P2
    F1 -. navbar .-> P1
```

| Layer | Responsibility |
|---|---|
| **PHP + MySQL** | Landing page, user accounts (register, login, logout, sessions), team and contact pages |
| **Flask** | Opens the webcam, runs detection on every frame and streams the result to the browser |
| **TensorFlow / Keras** | Loads the trained CNN (`mymodel.h5`) and predicts *mask* or *no mask* |
| **OpenCV** | Captures frames, finds faces with `haarcascade_frontalface_default.xml`, draws the boxes |

## 🔬 The model

### Dataset

| Split | 😷 With mask | 🙂 Without mask | Total |
|---|---:|---:|---:|
| Training | 5,000 | 5,000 | **10,000** |
| Validation | 400 | 400 | **800** |

The images come from a public Kaggle face-mask dataset ([Face Mask ~12K Images](https://www.kaggle.com/datasets/ashishjangra27/face-mask-12k-images-dataset)). The two classes are perfectly balanced.

### Pre-processing and augmentation

| Step | Why |
|---|---|
| **Grayscale conversion** | The colour of a mask shouldn't affect the decision. It also cuts the input size to a third |
| **Resize to 150 × 150** | Gives the network a fixed input shape |
| **Normalization (÷255)** | Scales pixels to the 0–1 range for faster, more stable training |
| **Augmentation**: rotation ±20°, shift 10%, shear 10%, zoom 10%, horizontal flip | Makes the model robust to pose and framing, and reduces overfitting |

### CNN architecture

```mermaid
flowchart LR
    I[Input<br/>150×150×1] --> C1[Conv2D 32<br/>3×3 · ReLU]
    C1 --> M1[MaxPool 2×2]
    M1 --> BN[BatchNorm]
    BN --> C2[Conv2D 64<br/>3×3 · ReLU]
    C2 --> M2[MaxPool 2×2]
    M2 --> FL[Flatten]
    FL --> D1[Dense 128<br/>ReLU]
    D1 --> DO[Dropout 0.2]
    DO --> O[Dense 1<br/>Sigmoid]
```

<details>
<summary><b>📋 Full layer summary (10.6 M parameters)</b></summary>

| Layer | Output shape | Parameters |
|---|---|---:|
| Conv2D (32, 3×3, ReLU) | 148 × 148 × 32 | 320 |
| MaxPooling2D (2×2) | 74 × 74 × 32 | 0 |
| BatchNormalization | 74 × 74 × 32 | 128 |
| Conv2D (64, 3×3, ReLU) | 72 × 72 × 64 | 18,496 |
| MaxPooling2D (2×2) | 36 × 36 × 64 | 0 |
| Flatten | 82,944 | 0 |
| Dense (128, ReLU) | 128 | 10,616,960 |
| Dropout (0.2) | 128 | 0 |
| Dense (1, Sigmoid) | 1 | 129 |
| **Total** | | **10,636,033** |

</details>

### Training setup

| Setting | Value |
|---|---|
| Optimizer | Adam (initial learning rate 1e-3) |
| Loss | Binary cross-entropy |
| Batch size | 32 |
| Max epochs | 30 |
| Callbacks | `EarlyStopping` (patience 4, on validation loss) and `ReduceLROnPlateau` (patience 2) |
| Platform | Google Colab |

## 📈 Results

| Metric | Training | Validation |
|---|---:|---:|
| **Accuracy** | **97.5%** | **~99%** |
| **Loss** | 0.070 | 0.027 |

- Validation accuracy passed **95% by epoch 2** and peaked at **99.25%**.
- Reducing the learning rate when progress stalled added the last 1–2% of accuracy.
- Validation accuracy is slightly *higher* than training accuracy. That's expected here, because augmentation and dropout are only active during training.

> 📄 The methodology, literature review and results are written up in the project paper: [**Real-Time Face Mask Detection Using Deep Learning**](docs/Group4_EDAI_Real_Time_Face_Mask_Delectation_Using_Deep_Learning.pdf).

## 🚀 Getting started

### Prerequisites

| Requirement | Used for |
|---|---|
| Python 3.8+ | Detection model and Flask server |
| A webcam | Live input |
| [XAMPP](https://www.apachefriends.org/) (Apache + MySQL + PHP) | *Optional*: landing page and login system |

### 1️⃣ Clone and install

```bash
git clone https://github.com/avinashdhakne/Face-mask-Detection-1.git
cd Face-mask-Detection-1

python -m venv venv
# Windows: venv\Scripts\activate   |   macOS/Linux: source venv/bin/activate

pip install tensorflow opencv-python numpy matplotlib flask
```

### 2️⃣ Run the live detector

**Option A: in the browser (Flask)**

```bash
python app.py
```

Open **http://127.0.0.1:5000** and allow camera access. The annotated stream appears on the page.

**Option B: desktop window (OpenCV only)**

```bash
python hei.py
```

A window called `LIVE` opens. Press **Esc** to quit.

### 3️⃣ *(Optional)* Run the full website with login

1. Copy the project into XAMPP's `htdocs` folder and **name the folder `EDI`**. The navigation links point to `http://localhost/EDI/...`.
2. Start **Apache** and **MySQL** from the XAMPP control panel.
3. In phpMyAdmin, create the database and the users table:

   ```sql
   CREATE DATABASE login_register;
   USE login_register;

   CREATE TABLE users (
       id       INT AUTO_INCREMENT PRIMARY KEY,
       username VARCHAR(100) NOT NULL,
       email    VARCHAR(255) NOT NULL UNIQUE,
       password VARCHAR(255) NOT NULL
   );
   ```

4. Update the database credentials in `Login_Register/configure.php` to match your MySQL setup.
5. Start the Flask app (`python app.py`), then open **http://localhost/EDI/index.php** and click **Let's Start**.

### 4️⃣ *(Optional)* Retrain the model

Open `Group4_Face_mask_detection_model_EDAI.ipynb` in Google Colab, point the two `flow_from_directory` paths at your copy of the dataset (`Train/` and `Validation/` folders, one sub-folder per class), and run every cell. The notebook saves the trained model as `model.h5`.

> 💡 **Two model files exist.** The Flask app (`camera.py`) and `hei.py` use the bundled **`mymodel.h5`**, which takes 150×150 **RGB** input. `main.py` expects the notebook's **`model.h5`**, which takes 150×150 **grayscale**, normalized input. Train the notebook first if you want to use `main.py`.

## 📁 Project structure

```text
Face-mask-Detection-1/
│
├── 🧠 Model & detection
│   ├── Group4_Face_mask_detection_model_EDAI.ipynb   # Training notebook (Colab)
│   ├── mymodel.h5                                    # Trained CNN used by the app
│   ├── haarcascade_frontalface_default.xml           # OpenCV face detector
│   ├── camera.py                                     # Video class: capture → detect → classify → JPEG
│   ├── app.py                                        # Flask server + MJPEG streaming route
│   ├── hei.py                                        # Desktop demo (RGB model)
│   └── main.py                                       # Desktop demo (grayscale model.h5)
│
├── 🌐 Flask templates
│   └── templates/
│       ├── base.html                                 # Bootstrap 5 layout + navbar
│       └── main.html                                 # Live detection page
│
├── 🖥️ PHP website
│   ├── index.php · style.css                         # Animated landing page
│   ├── contact.php · StyleContact.css                # Contact page
│   ├── Login_Register/                               # Register · login · welcome · logout (MySQL)
│   ├── Join Our Team/                                # Team profile page
│   └── Annimatd_images/                              # Landing page artwork
│
└── 📄 Documentation
    ├── docs/Group4_EDAI_Real_Time_Face_Mask_Delectation_Using_Deep_Learning.pdf
    ├── Image1.png                                    # Team slide
    └── Image2.png                                    # Project flow diagram
```

## 🛠️ Tech stack

| Area | Technologies |
|---|---|
| **Deep learning** | TensorFlow, Keras (CNN, `ImageDataGenerator`, callbacks) |
| **Computer vision** | OpenCV (Haar Cascade, video capture, drawing) |
| **Data and visualization** | NumPy, Pandas, Matplotlib, Pillow |
| **Backend** | Flask (Python), PHP |
| **Database** | MySQL (phpMyAdmin) |
| **Frontend** | HTML5, CSS3 animations, Bootstrap 5, Font Awesome |
| **Tooling** | Google Colab, PyCharm, XAMPP |

## ⚠️ Known limitations

We list these openly so anyone building on the project knows where to start:

- **Face detection**: Haar Cascades work best on frontal, well-lit faces. Faces seen from the side, partly hidden or in low light can be missed.
- **Two classes only**: the model doesn't flag *incorrectly* worn masks (for example, a mask below the nose).
- **Local setup**: the URLs are hard-coded for `localhost`, and the webcam is fixed to device `0`.
- **Prototype authentication**: the PHP login is a learning prototype. It doesn't use prepared statements or modern password hashing, so it shouldn't be used in production as it is.

## 🗺️ Roadmap

- [ ] Replace the Haar Cascade with a deep face detector (OpenCV DNN, MTCNN or RetinaFace) for better accuracy across angles and lighting
- [ ] Add a third class, **"mask worn incorrectly"**
- [ ] Use transfer learning (MobileNetV2 or EfficientNet) for a smaller, faster model that suits edge devices
- [ ] Count compliance and show live statistics on a dashboard
- [ ] Send alerts when an unmasked person is detected in a restricted zone
- [ ] Harden authentication with prepared statements and `password_hash()`
- [ ] Add a `requirements.txt` and a Docker setup for one-command start-up
- [ ] Support IP / CCTV camera streams as input

## 👥 Team

Built as a team project (Group 4) in the **Department of Computer Engineering, [Vishwakarma Institute of Technology, Pune](https://www.vit.edu/)**.

<div align="center">

| Devanshu K. Dalal | Jay P. Deshmukh | Tanmay P. Deshmukh | Avinash S. Dhakne | Pratik R. Dhamal |
|:---:|:---:|:---:|:---:|:---:|

**Project guide:** Prof. Rajshree Akolkar

</div>

The project was originally developed in [devanshukd04/Face-mask-Detection](https://github.com/devanshukd04/Face-mask-Detection). This repository is a fork.

## 🙏 Acknowledgements

- Kaggle and the dataset authors for the face-mask image dataset
- The [OpenCV](https://opencv.org/) team for the pre-trained Haar Cascade face detector
- [TensorFlow / Keras](https://www.tensorflow.org/) and [Flask](https://flask.palletsprojects.com/)
- The research papers cited in our [project report](docs/Group4_EDAI_Real_Time_Face_Mask_Delectation_Using_Deep_Learning.pdf)

---

<div align="center">

**Stay safe. Mask up. 😷**

If this project helped or inspired you, please consider giving it a ⭐

</div>
