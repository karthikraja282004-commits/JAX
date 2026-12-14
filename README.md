# JAX: Hybrid Online-Offline Multimodal AI Assistant (MCA Final-Year Project)

Optimized for **Windows 8 GB RAM / Intel Core i5-7200U** and ready to open directly in **Google Antigravity IDE**.

## Features Included (4 Core Agents + 6 Smart Add-Ons)
1. **OS Automation Agent + Pydantic Safety Gate** (`backend/os_tools.py`)
2. **Screen Vision Agent ("JAX Eyes")** (`backend/vision_3d.py`)
3. **Hybrid RAG Agent (FAISS + Rank-BM25 + Page Citations)** (`backend/rag_engine.py`)
4. **3D Hologram Studio** (Photo -> 3D via TripoSR API + Three.js + Mouse & MediaPipe Hand Gestures + `.STL`/`.OBJ` export)
5. **Apple Siri-Style Glowing Orb & Dynamic Island HUD** (`frontend/index.html`)
6. **Multilingual Tamil + English + Tanglish Voice Control** (`backend/voice_multilingual.py`)
7. **Face-Unlock Biometric Greeting** (`backend/vision_3d.py`)
8. **One-Command Smart Routines** (Coding Mode, Viva Mode, Study Mode)
9. **Proactive System Guardian** (`psutil` RAM/CPU/Battery auto alerts)
10. **SQLite Memory & Live Analytics Dashboard** (`backend/database.py`)

## Quick Start in Google Antigravity IDE (Windows)
1. Open the `d:\jax` folder in **Google Antigravity IDE**.
2. `.env` is pre-created from `.env.example` — add your free **Groq API Key** (`https://console.groq.com`) in `GROQ_API_KEY` for cloud LLM replies.
3. Create virtual env & install packages:
   ```powershell
   uv venv --python 3.11
   .\.venv\Scripts\Activate.ps1
   uv pip install -r requirements.txt
   ```
4. (Optional Offline Fallback) Install Ollama and pull the 8GB-RAM-safe 1.5B model:
   ```powershell
   ollama pull qwen2.5:1.5b
   ```
5. Run FastAPI server:
   ```powershell
   uvicorn backend.main:app --reload --port 8000
   ```
6. Open `http://localhost:8000` in Chrome/Edge!

## Free Online Deployment (HTTPS for Browser Mic & Webcam)
- Push this folder to GitHub and connect it to **Render.com** (uses `render.yaml`) or **Hugging Face Spaces (Docker)** (uses `Dockerfile`).
- Add `GROQ_API_KEY` in Environment Variables. Your live HTTPS URL will support browser Voice Control + Webcam Hand Gestures automatically!
