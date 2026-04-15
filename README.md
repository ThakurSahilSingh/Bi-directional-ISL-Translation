<div align="center">

# 🤟 Bidirectional Indian Sign Language Translation System

**Real-time, deep-learning-powered translation between Indian Sign Language and English**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18-61dafb?style=flat-square&logo=react&logoColor=black)](https://react.dev)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-0097a7?style=flat-square)](https://mediapipe.dev)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ed?style=flat-square&logo=docker&logoColor=white)](https://docker.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

</div>

---

## 📖 Overview

The **Bidirectional ISL Translation System** is a full-stack AI application that bridges communication between the Deaf/Hard-of-Hearing community and hearing individuals. It provides two translation directions:

| Direction | Pipeline |
|-----------|----------|
| **Sign → Text** | Webcam / Video → MediaPipe Holistic Landmarks → CNN + BiLSTM + Attention → English text |
| **Text → Sign** | English text → ISL Gloss (SOV reorder) → Avatar keyframe animation |

Real-time webcam inference is delivered via **WebSocket** with a sliding-window landmark buffer, achieving sub-second latency.

---

## ✨ Features

- 🎥 **Live Webcam Recognition** — WebSocket streaming with auto-reconnect (max 3 attempts, exponential backoff)
- 📁 **Video File Upload** — REST endpoint with upload progress bar and 50 MB file-size guard
- 🤖 **Deep Learning Model** — 1-D CNN + Bidirectional LSTM + Attention pooling (258-dim MediaPipe Holistic vectors)
- 🏆 **Top-K Predictions** — Displays ranked alternatives with animated confidence bars
- 📝 **Text-to-Sign Avatar** — Canvas-rendered stick-figure avatar with speed control (0.5×–2×) and scrub bar
- 🔤 **ISL Gloss Engine** — English → ISL SOV reorder, suffix normalisation, 60+ word vocabulary
- 💾 **Copy to Clipboard** — One-click copy for recognised sentences and gloss tokens
- 📊 **Live Backend Status** — Home page polls `/api/health` and `/api/model/status` on load
- 🐳 **Docker + Kubernetes** — Multi-stage Docker builds, `docker-compose`, and K8s manifests (EKS-ready)
- 📈 **Training Pipeline** — Early stopping, CosineAnnealing LR, AdamW, label smoothing, confusion matrix export

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                          React 18 Frontend                           │
│                                                                      │
│  ┌──────────────┐   ┌──────────────────┐   ┌────────────────────┐   │
│  │ WebcamCapture│   │ PredictionDisplay│   │    AvatarPlayer    │   │
│  │  (react-     │   │  (top-k + conf   │   │  (canvas + speed   │   │
│  │   webcam)    │   │   bars + copy)   │   │   control + scrub) │   │
│  └──────┬───────┘   └──────────────────┘   └──────────┬─────────┘   │
│         │ WebSocket frames (JPEG)                      │ REST POST   │
└─────────┼────────────────────────────────────────────-─┼────────────┘
          │                                              │
          ▼                                              ▼
┌──────────────────────────────────────────────────────────────────────┐
│                      FastAPI Backend (Python)                        │
│                                                                      │
│  ┌────────────────┐  ┌──────────────────┐  ┌──────────────────────┐ │
│  │  LandmarkSvc   │  │   ModelService   │  │    GlossConverter    │ │
│  │  (MediaPipe    │  │  (CNN+BiLSTM     │  │  (English → ISL SOV  │ │
│  │   Holistic     │  │   +Attention     │  │   reorder + suffix   │ │
│  │   258-dim)     │  │   top-k infer)   │  │   normalisation)     │ │
│  └────────────────┘  └──────────────────┘  └──────────────────────┘ │
│                                                   │                  │
│                                                   ▼                  │
│                                        ┌──────────────────────────┐ │
│                                        │      AvatarService       │ │
│                                        │  (70+ gloss animation    │ │
│                                        │   keyframe database)     │ │
│                                        └──────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────┘
          │
          ▼
┌──────────────────────────────────────────────────────────────────────┐
│                         ML Pipeline                                  │
│                                                                      │
│  prepare_data.py  →  sign_model.py  →  train.py  →  predict.py      │
│  (MediaPipe +         (ISLDataset +    (AdamW +      (real-time      │
│   augmentation)        CNN+BiLSTM)     early stop)    top-k CLI)     │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 🧠 Model Architecture

The core recognition model is a **CNN + Bidirectional LSTM + Attention** network (`ml/models/sign_model.py`):

```
Input  (Batch, T=30 frames, 258 features)
  ↓
1-D CNN Block  (Conv1d × 2 → BatchNorm → ReLU → MaxPool → Dropout)
  → output: (Batch, T/2, 128 channels)
  ↓
Bidirectional LSTM  (2 layers, hidden=128, dropout=0.3)
  → output: (Batch, T/2, 256)
  ↓
Learned Attention Pooling  (softmax-weighted sum over time steps)
  → output: (Batch, 256)
  ↓
Fully Connected  (256 → 64 → ReLU → Dropout → num_classes)
  → logits: (Batch, num_classes)
```

**Landmark vector (258-dim):**
- 33 Pose keypoints × 4 (x, y, z, visibility) = 132
- 21 Left-hand keypoints × 3 (x, y, z) = 63
- 21 Right-hand keypoints × 3 (x, y, z) = 63

**Training configuration:**
- Optimiser: AdamW (`lr=1e-3`, `weight_decay=1e-4`)
- Scheduler: CosineAnnealingLR
- Loss: CrossEntropyLoss with `label_smoothing=0.1`
- Early stopping: patience configurable via `--patience`
- Outputs: `sign_model.pth`, `label_map.npy`, `training_history.json`, `confusion_matrix.json`

---

## 📁 Project Structure

```
isl-translation-system/
│
├── backend/                        # FastAPI application
│   ├── Dockerfile
│   ├── requirements.txt
│   └── app/
│       ├── main.py                 # Lifespan, CORS, middleware, static serving
│       ├── routes/
│       │   ├── health.py           # GET /api/health, GET /api/model/status
│       │   ├── sign_to_text.py     # POST /api/sign-to-text, WS /api/ws/sign-to-text
│       │   └── text_to_sign.py     # POST /api/text-to-sign, GET /api/glossary
│       ├── services/
│       │   ├── model_service.py    # PyTorch inference + top-k predictions
│       │   ├── landmark_service.py # MediaPipe Holistic landmark extraction
│       │   ├── gloss_service.py    # English → ISL gloss (SOV reorder)
│       │   └── avatar_service.py   # Gloss → animation keyframes (70+ entries)
│       ├── schemas/
│       │   ├── prediction.py       # PredictionResponse, TopKPrediction
│       │   └── gloss.py            # TextToSignRequest, TextToSignResponse
│       └── utils/
│           └── video.py            # Video decode, FPS subsampling, frame resize
│
├── frontend/                       # React 18 SPA
│   ├── Dockerfile
│   ├── nginx.conf
│   ├── package.json
│   └── src/
│       ├── App.js                  # Router setup
│       ├── components/
│       │   ├── WebcamCapture.js    # WebSocket + auto-reconnect + error state
│       │   ├── AvatarPlayer.js     # Canvas avatar + speed + scrub bar
│       │   ├── PredictionDisplay.js# Top-k + confidence bars + clipboard
│       │   └── Navbar.js
│       ├── pages/
│       │   ├── HomePage.js         # Live backend status widget
│       │   ├── SignToTextPage.js    # Webcam + upload + progress bar
│       │   └── TextToSignPage.js   # Text input + gloss tokens + avatar
│       └── services/
│           └── api.js              # Axios + interceptors + retry logic
│
├── ml/                             # Offline ML pipeline
│   ├── requirements.txt
│   ├── models/
│   │   └── sign_model.py           # ISLDataset + SignLanguageCNNLSTM
│   ├── preprocessing/
│   │   └── prepare_data.py         # Extract landmarks + data augmentation
│   ├── training/
│   │   └── train.py                # Training loop + early stopping + metrics
│   └── inference/
│       └── predict.py              # Real-time CLI demo (webcam + top-k)
│
├── deployment/
│   ├── docker-compose.yml          # Full-stack local deployment
│   ├── Dockerfile                  # Production multi-stage build
│   └── k8s/
│       ├── namespace.yaml
│       ├── backend-deployment.yaml
│       ├── frontend-deployment.yaml
│       └── ingress.yaml
│
├── .env.example                    # Environment variable template
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites

| Tool | Version |
|------|---------|
| Python | 3.10+ |
| Node.js | 18+ |
| npm | 9+ |
| Docker | 24+ *(optional)* |
| Webcam | any USB/built-in |

---

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/<your-username>/isl-translation-system.git
cd isl-translation-system
```

---

### 2️⃣ Environment Setup

```bash
cp .env.example .env
# Edit .env if your paths / ports differ
```

---

### 3️⃣ Backend

```bash
cd backend
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

| URL | Description |
|-----|-------------|
| `http://localhost:8000` | Backend root |
| `http://localhost:8000/docs` | Interactive Swagger UI |
| `http://localhost:8000/redoc` | ReDoc documentation |

---

### 4️⃣ Frontend

```bash
cd frontend
npm install
npm start
```

App available at **`http://localhost:3000`**

> The `package.json` proxy is pre-configured to forward `/api` requests to `http://localhost:8000`.

---

### 5️⃣ ML Pipeline (Train from Scratch)

```bash
cd ml
pip install -r requirements.txt

# Step 1 — Extract MediaPipe landmarks from dataset videos/images
python preprocessing/prepare_data.py \
    --data-dir data/raw \
    --out-dir data/processed \
    --augment --samples-per-aug 3

# Step 2 — Train the CNN + BiLSTM model
python training/train.py \
    --data-dir data/processed \
    --out-dir models \
    --epochs 100 \
    --batch-size 32 \
    --patience 10

# Step 3 — Real-time inference demo (webcam)
python inference/predict.py --model models/sign_model.pth
```

Trained artifacts saved to `ml/models/`:

| File | Description |
|------|-------------|
| `sign_model.pth` | PyTorch model weights |
| `label_map.npy` | Class index ↔ sign label mapping |
| `training_history.json` | Loss / accuracy per epoch |
| `confusion_matrix.json` | Per-class confusion data |

---

### 6️⃣ Docker (Full Stack)

```bash
cd deployment
docker-compose up --build
```

| Service | Port |
|---------|------|
| Frontend (Nginx) | `3000` |
| Backend (FastAPI) | `8000` |

---

### 7️⃣ Kubernetes (Production)

```bash
kubectl apply -f deployment/k8s/namespace.yaml
kubectl apply -f deployment/k8s/
```

---

## 🌐 API Reference

### REST Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Liveness check |
| `GET` | `/api/model/status` | Model loaded state, num_classes, device |
| `POST` | `/api/sign-to-text` | Upload video file → predicted text + top-k |
| `POST` | `/api/text-to-sign` | English text → gloss tokens + animation frames |
| `GET` | `/api/glossary` | List of all supported ISL signs |

### WebSocket

| Endpoint | Description |
|----------|-------------|
| `WS /api/ws/sign-to-text` | Stream JPEG webcam frames → receive JSON predictions |

**WebSocket message format:**

```jsonc
// Client → Server
{ "frame": "<base64-JPEG>" }

// Server → Client
{
  "text": "HELLO",
  "confidence": 0.94,
  "top_k": [
    { "text": "HELLO",  "confidence": 0.94 },
    { "text": "HI",     "confidence": 0.04 },
    { "text": "GREET",  "confidence": 0.02 }
  ],
  "processing_time": 0.031
}
```

---

## 📊 Datasets

| Dataset | Content | Usage |
|---------|---------|-------|
| [Indian-Sign-Language-dataset](https://github.com/imRishabhGupta/Indian-Sign-Language-Recognition) | Static ISL gesture images (A–Z + words) | Pre-training / static signs |
| [ISLTranslate](https://islrtc.nic.in/) | Continuous ISL sign videos | Sequence model training |
| [INCLUDE](https://zenodo.org/record/4010759) | 263 ISL signs, 4,287 videos, 15 signers | Fine-tuning |

> **Note:** Datasets are **not** included in this repository. Download them separately and place under `ml/data/raw/`. See `ml/data/README.md` for directory layout.

---

## 🖥️ Screenshots

| Sign → Text (Live Webcam) | Text → Sign (Avatar) |
|---------------------------|----------------------|
| *Webcam feed + real-time prediction + top-k confidence bars* | *Text input + ISL gloss tokens + avatar animation with speed control* |

---

## ⚙️ Configuration

All runtime configuration is via environment variables (`.env`):

| Variable | Default | Description |
|----------|---------|-------------|
| `BACKEND_HOST` | `0.0.0.0` | FastAPI bind host |
| `BACKEND_PORT` | `8000` | FastAPI bind port |
| `MODEL_PATH` | `ml/models/sign_model.pth` | PyTorch weights path |
| `LABEL_MAP_PATH` | `ml/models/label_map.npy` | Label mapping path |
| `REACT_APP_API_URL` | `http://localhost:8000/api` | Frontend → backend REST base URL |
| `REACT_APP_WS_URL` | `ws://localhost:8000/api/ws` | Frontend WebSocket URL |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **Frontend** | React 18, React Router v6, Axios, react-webcam, Canvas API |
| **Backend** | FastAPI 0.104, Uvicorn, Pydantic v2, Loguru, aiofiles |
| **ML / CV** | PyTorch 2.1, MediaPipe 0.10 (Holistic), OpenCV 4.8, scikit-learn |
| **Deployment** | Docker (multi-stage), docker-compose, Kubernetes, Nginx |
| **Protocol** | WebSocket (real-time), REST (upload / text-to-sign) |

---

## 📂 Key Implementation Highlights

### Landmark Extraction (`landmark_service.py`)
- Uses **MediaPipe Holistic** — captures pose (33 kp), left hand (21 kp), right hand (21 kp)
- Each frame produces a **258-dimensional float32 vector**
- Frame resized to 640×480 before processing; `writeable=False` optimisation for speed

### ISL Gloss Conversion (`gloss_service.py`)
- Tokenises and lowercases English input
- Strips function words (articles, prepositions, auxiliary verbs)
- Normalises word suffixes (`-tion`, `-ness`, `-ing`, `-ed`, `-er`, `-ly`, `-s`) — longest-first
- **SOV reorder:** pushes subject pronouns first, verb stems last
- Maps tokens to a 60+ word ISL vocabulary; unknown words are finger-spelled as `FS(word)`

### Real-time WebSocket Inference (`sign_to_text.py`)
- Sliding window buffer of 30 frames
- Runs inference every frame once buffer is full; returns top-k predictions
- Auto-closes with WS code `1011` on server error

### Data Augmentation (`prepare_data.py`)
- **Gaussian jitter** — adds positional noise to landmarks
- **Scale jitter** — randomly scales landmark magnitudes
- **Time warp** — random temporal resampling of sequences
- Configurable via `--augment`, `--samples-per-aug`, `--samples-per-class`

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Commit your changes: `git commit -m 'Add my feature'`
4. Push to the branch: `git push origin feature/my-feature`
5. Open a Pull Request

---

## 👨‍💻 Author

**Sahil**
Major Project — B.E. / B.Tech Final Year
*Bidirectional Indian Sign Language Translation System*

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">
Made with ❤️ to make communication accessible for everyone
</div>
