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
- [ ] **2. Foundation**
  - [ ] 2a. Options and data models
  - [ ] 2b. Ollama client (chat with images, embeddings, output cleanup)
- [ ] **3. FAISS store**
  - [ ] 3a. Cosine index with string ids: upsert, remove, filtered search
  - [ ] 3b. Atomic persistence with a consistency check on load
- [ ] **4. Frame extraction**
  - [ ] 4a. Duration probe and scene-change detection
  - [ ] 4b. Dynamic frame budget
  - [ ] 4c. Full-size frames for faces, downscaled frames for the vision model
- [ ] **5. Personalization**
  - [ ] 5a. SCRFD detector (anchors, NMS, landmarks)
  - [ ] 5b. ArcFace embedder (5-point alignment)
  - [ ] 5c. Known-people database
  - [ ] 5d. Whole-video identity resolver
  - [ ] 5e. Pending unknown faces: list, name, delete, auto-resolve look-alikes
- [ ] **6. Tags**: taxonomy, alias normalization, embedding snap
- [ ] **7. Summarization**
  - [ ] 7a. Prompts and output parsers
  - [ ] 7b. Single-pass mode (all frames in one call)
  - [ ] 7c. Two-stage mode (captions, identity smoothing, summary)
  - [ ] 7d. Tag pass
- [ ] **8. Search**
  - [ ] 8a. BM25 and reciprocal rank fusion
  - [ ] 8b. Indexer: full build and incremental update
  - [ ] 8c. Filter extraction and query rewriting
  - [ ] 8d. Hybrid searcher
  - [ ] 8e. Cited answer composition
- [ ] **9. App facade and CLI**
- [ ] **10. End-to-end check on real video, README**
