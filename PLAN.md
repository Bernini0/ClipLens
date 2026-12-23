# Plan

Local video summarization, personalization and search. One commit per step.

## Components

| Feature | Implementation |
|---|---|
| Frames | ffmpeg + OpenCV |
| Vision, text, embeddings | Ollama HTTP API |
| Face detect / embed | SCRFD + ArcFace (ONNX) |
| Clip vectors, known faces, pending faces, tag matching | FAISS |
| Keyword search | BM25, fused with FAISS by rank |

## Steps

- [x] **1. Scaffold**: package, dependencies, plan.
- [x] **2. Foundation**
  - [x] 2a. Options and data models
  - [x] 2b. Ollama client (chat with images, embeddings, output cleanup)
- [x] **3. FAISS store**
  - [x] 3a. Cosine index with string ids: upsert, remove, filtered search
  - [x] 3b. Atomic persistence with a consistency check on load
- [x] **4. Frame extraction**
  - [x] 4a. Duration probe and scene-change detection
  - [x] 4b. Dynamic frame budget
  - [x] 4c. Full-size frames for faces, downscaled frames for the vision model
- [x] **5. Personalization**
  - [x] 5a. SCRFD detector (anchors, NMS, landmarks)
  - [x] 5b. ArcFace embedder (5-point alignment)
  - [x] 5c. Known-people database
  - [x] 5d. Whole-video identity resolver
  - [x] 5e. Pending unknown faces: list, name, delete, auto-resolve look-alikes
- [x] **6. Tags**: taxonomy, alias normalization, embedding snap
- [x] **7. Summarization**
  - [x] 7a. Prompts and output parsers
  - [x] 7b. Single-pass mode (all frames in one call)
  - [x] 7c. Two-stage mode (captions, identity smoothing, summary)
  - [x] 7d. Tag pass
- [x] **8. Search**
  - [x] 8a. BM25 and reciprocal rank fusion
  - [x] 8b. Indexer: full build and incremental update
  - [x] 8c. Filter extraction and query rewriting
  - [x] 8d. Hybrid searcher
  - [x] 8e. Cited answer composition
- [x] **9. App facade and CLI**
- [x] **10. End-to-end check on real video, README**
