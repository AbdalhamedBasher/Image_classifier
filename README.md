# 🧠 RadiologyAI — Chest X-Ray Diagnostic Assistant

AI-powered chest X-ray classifier that assists radiologists with diagnosis using deep learning and medical knowledge retrieval (RAG).

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white)

## ✨ Features

- **18-Pathology Classification** — Uses TorchXRayVision DenseNet (pre-trained on multiple chest X-ray datasets)
- **Medical Knowledge RAG** — ChromaDB + Sentence-Transformers for context-aware diagnosis support
- **AI Diagnostic Reports** — Gemini API generates structured radiology reports (with template fallback)
- **Premium Web UI** — Dark-themed, responsive interface with drag-and-drop upload and animated results

## 🏗️ Architecture

```
Upload Image → FastAPI Backend
                 ├── TorchXRayVision (Classification)
                 ├── ChromaDB RAG (Medical Knowledge Retrieval)
                 └── Gemini / Template (Report Generation)
              → Diagnostic Report + Findings
```

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/RadiologyAI.git
cd RadiologyAI  # or your repo folder name
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

### 2. (Optional) Add Gemini API Key

```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

> Without a Gemini key, the app uses template-based reports (fully functional).

### 3. Run

```bash
python main.py
```

Open **http://localhost:8000** in your browser.

FastAPI docs are available at **http://localhost:8000/docs**.

### Notes

- First run downloads model weights (TorchXRayVision), embedding models (Sentence-Transformers), and creates a local `chroma_db/` cache (ignored by git).
- Initial startup can take a few minutes on CPU while models initialize.
- Recommended Python: 3.10–3.11 for best dependency compatibility.

## 📁 Project Structure

```
├── main.py                 # FastAPI application & endpoints
├── classifier.py           # TorchXRayVision chest X-ray classifier
├── rag_engine.py           # ChromaDB medical knowledge RAG engine
├── report_generator.py     # Gemini AI / template report generator
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── knowledge_base/         # Medical knowledge documents for RAG
│   ├── pathologies.txt
│   ├── differential_diagnosis.txt
│   └── guidelines.txt
└── static/                 # Frontend web UI
    ├── index.html
    ├── style.css
    └── app.js
```

## ⚕️ Supported Pathologies

Atelectasis · Consolidation · Infiltration · Pneumothorax · Edema · Emphysema · Fibrosis · Effusion · Pneumonia · Pleural Thickening · Cardiomegaly · Nodule · Mass · Hernia · Lung Lesion · Fracture · Lung Opacity · Enlarged Cardiomediastinum

## ⚠️ Disclaimer

This tool is a **diagnostic aid only**. It does not replace professional clinical judgment. All findings must be validated by a qualified radiologist.

## 📄 License

MIT
