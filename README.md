# EcoWatch AI — Satellite-Based Forest Intelligence System

> Real-time deforestation detection powered by Attention U-Net, Google Earth Engine, and a decoupled FastAPI + Streamlit stack.

**Developers:** Reeva Kanakhara &nbsp;·&nbsp; Simoli Akhiyaniya

---

## The Problem

Legacy monitoring carries a **Detection-to-Action (D2A) latency of 30–60 days** — by the time a clearing event is processed, verified, and escalated, the damage has multiplied. EcoWatch AI closes this gap to **under 2 minutes**.

---

## Team

| Member | Role | Scope |
|---|---|---|
| **Reeva Kanakhara** | Technical & ML Lead | Attention U-Net · GEE Pipeline · FastAPI Backend |
| **Simoli Akhiyaniya** | Product & Frontend Lead | Streamlit Dashboard · Band Switching UI · PDF Reports |

---

## System Architecture

![EcoWatch AI Architecture](./assets/ecowatch%20workflow%20(1).png)

Three fully decoupled layers:

- **Brain** — GEE fetches Sentinel-2 L2A patches → NDVI computed → Attention U-Net runs inference
- **Bridge** — FastAPI (`localhost:8000`) handles authenticated requests, runs the ML pipeline, and packages results as JSON
- **Face** — Streamlit (`localhost:8501`) consumes the API and renders maps, band composites, trend charts, and PDF reports

---

## ML Methodology

### Input
Hansen Global Forest Change dataset (UMD, 2000–2024) used for training. Each patch is a **64×64×1 single-channel NDVI tensor**:

$$NDVI = \frac{B8 - B4}{B8 + B4}$$

### Model — Attention U-Net

4-level encoder-decoder with **soft attention gates** on every skip connection. Attention suppresses noise (cloud shadows, water) and focuses on deforested pixels:

$$\hat{x}_i^l = \alpha_i^l \cdot x_i^l, \qquad \alpha_i^l = \sigma_2\!\left(\psi^T \sigma_1\!\left(W_x^T x_i^l + W_g^T g_i + b_g\right)\right)$$

| Metric | Value |
|---|---|
| Accuracy | **95.4%** |
| Precision | **0.96** |
| Recall | **0.94** |
| F1 Score | **0.95** |
| IoU | **0.912** |

### Loss Function

$$\mathcal{L} = 0.5\,\mathcal{L}_{\text{Focal}}(\alpha=0.25,\,\gamma=2) + 0.5\,\mathcal{L}_{\text{Dice}}$$

Handles severe class imbalance between intact forest (majority) and cleared pixels (minority).

### Training Data
- **Source:** Hansen GFC `lossyear` band — binary loss masks 2001–2024
- **Hotspots:** 12 coordinates across Mizoram, Nagaland, Amazon, Congo Basin
- **Augmentation:** ×4 rotations per patch → **48 training patches total**
- **Optimizer:** Adam · lr=1e-4 · 50 epochs · batch size 4

---

## Monitored Locations

| Region | LAT | LON | Risk |
|---|---|---|---|
| 🇮🇳 Mizoram, India | +23.1645 | +92.9376 | MODERATE |
| 🇮🇳 Nagaland, India | +26.1584 | +94.5624 | HIGH |
| 🇧🇷 Amazon, Brazil | −3.4653 | −62.2159 | CRITICAL |
| 🇨🇩 Congo Basin, DRC | −0.7893 | +23.6560 | HIGH |

---

## Features

| Feature | Description |
|---|---|
| **Multi-Spectral Band Switching** | True Color (RGB) · False Color NIR (NDVI) · SWIR — rendered as Plotly heatmaps |
| **Before / After Slider** | Jan 2000 baseline vs Dec 2024 deforestation mask with draggable split comparison |
| **Real-Time Map Overlays** | Folium interactive map with color-coded location markers and risk popups |
| **Run Live Inference** | Calls `/analyze` endpoint → Attention U-Net forward pass → JSON result with severity class |
| **System Sentinel** | 🟢 LOW `<8%` · 🟡 MODERATE `8–20%` · 🔴 HIGH `20–35%` · 🔴 CRITICAL `>35%` deforested fraction |
| **Automated PDF Reports** | ReportLab-generated PDF: location metadata, model metrics, inference results, risk classification |
| **Trend Analysis** | Monthly loss time-series with rolling average, cumulative area, and 24-year calendar heatmap |
| **Activity Log** | Real-time UTC-stamped event log with GREEN / AMBER / RED severity tags |

---

## Current System Status

| Component | Status | Notes |
|---|---|---|
| FastAPI Backend | 🟢 ONLINE | `http://127.0.0.1:8000` |
| Attention U-Net | 🟡 SIMULATION | `ecowatch_v1_final.keras` not found — place in `/backend` to activate |
| Google Earth Engine | 🔴 OFFLINE | Requires `ee.Initialize(project='ecowatch-ai-2026')` |
| System Sentinel | 🟢 SCANNING | All signals nominal |

---

## API

| Endpoint | Method | Description |
|---|---|---|
| `/analyze` | `GET` | Runs inference for `?lat=&lon=` — returns deforestation index, confidence, severity |

Response shape:
```json
{
  "status": "success",
  "deforestation_index": 0.21,
  "model_confidence": 0.94,
  "architecture": "Attention U-Net",
  "message": "Forest Intelligence Fetch Complete"
}
```

---

## Setup

**1. GEE Authentication**
```bash
pip install earthengine-api
earthengine authenticate
# Then set project in backend: ee.Initialize(project='ecowatch-ai-2026')
```

**2. Install & Run**
```bash
git clone https://github.com/your-org/ecowatch-ai.git && cd ecowatch-ai
pip install -r requirements.txt

# Terminal 1 — Backend
cd backend && uvicorn main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Frontend
cd frontend && streamlit run app.py --server.port 8501
```

> Place `ecowatch_v1_final.keras` in `/backend` before running to enable live inference.

---

## Roadmap

| Priority | Item | Context |
|---|---|---|
| 🔴 **Critical** | Load live model weights | `ecowatch_v1_final.keras` absent — system in simulation |
| 🔴 **Critical** | Fix GEE project auth | `ee.Initialize()` missing `project=` — blocks live satellite fetch |
| 🟡 **High** | Expand training data | 48 patches is small — add more hotspots and biomes |
| 🟡 **High** | Temporal change detection | 5-year quarterly diff maps with GeoJSON export per boundary |
| 🟢 **Planned** | SMS alerting | Twilio dispatch on CRITICAL detection with 24-hr deduplication |

---

## Stack

`Python 3.10+` · `TensorFlow / Keras` · `FastAPI` · `Streamlit` · `Google Earth Engine API` · `Folium` · `Plotly` · `ReportLab` · `scikit-image` · `NumPy`

---

## Acknowledgements

ESA Copernicus · Google Earth Engine · Hansen GFC Dataset (UMD) · Oktay et al. 2018 (*Attention U-Net*) · Lin et al. 2017 (*Focal Loss*)

---

*MIT License · EcoWatch AI — Closing the Detection-to-Action Gap in Tropical Deforestation Monitoring*
