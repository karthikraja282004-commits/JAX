# JAX Architecture Overview

JAX (Hybrid Online-Offline Multimodal AI Assistant) uses FastAPI and LangGraph to orchestrate four core agents:
1. OS Automation Agent with Pydantic Safety Gate (`OSToolRequest`).
2. Screen Vision Agent ("JAX Eyes") using `mss` + Pillow viewport/desktop capture.
3. Hybrid RAG Agent combining FAISS dense vector search and Rank-BM25 sparse keyword search via Reciprocal Rank Fusion (RRF).
4. 3D Hologram Studio powered by Three.js, MediaPipe webcam hand gestures, TripoSR Photo-to-3D API, and `.STL`/`.OBJ` mesh export.

Online mode uses Groq (`openai/gpt-oss-20b` / `qwen/qwen3.8-27b`) for low-latency reasoning, while offline fallback runs locally on Ollama (`llama3.2` / `qwen2.5:1.5b`) tailored for 8 GB RAM Windows laptops.
