# Frontend plan

A local web app over the existing `ClipLens` facade. One commit per step.

## Choices

- **FastAPI plus plain HTML, CSS and JavaScript modules.** No Node, no build step, no CDN: it installs
  with `uv sync` and works offline, like the rest of the app.
- **Started with `cliplens serve`**, listening on this computer only. The data is faces and home
  footage, and there is no login, so requests from other hosts and other websites are refused.
- **One video is processed at a time**, in the background. The browser polls for progress.

## Screens

| Screen | What it does |
|---|---|
| Footage | Ask bar on top. Below it, clips grouped by day, each day with a 24-hour strip marking when things happened. Tag filters. |
| Answer | Replaces the clip list after a question: the answer, its cited clips, then the near matches. |
| Clip | Player, summary, people, tags, delete. Has its own address, so Back works. |
| Add video | Drop a file; set camera, room and recording start. Progress shows on Footage. |
| People | Unnamed faces to name or delete, and enrolled people to add or remove. |

## Steps

- [x] **1. Plan**
- [ ] **2. Prepare the core for a server**
  - [ ] 2a. Progress callback from the summarizer
  - [ ] 2b. Delete a clip with its faces and files
  - [ ] 2c. Thumbnails, and browser-playable copies of AVI, MKV and WMV
  - [ ] 2d. Locking, so a search and a finishing job cannot corrupt each other
- [ ] **3. HTTP API and `cliplens serve`**
  - [ ] 3a. Clips, media and search
  - [ ] 3b. Upload and background jobs, with retry
  - [ ] 3c. People and faces
  - [ ] 3d. Host and origin checks
- [ ] **4. Footage and clip screens**
- [ ] **5. Ask and answer**
- [ ] **6. Add video and progress**
- [ ] **7. People screen**
- [ ] **8. Check in a real browser** (desktop, phone width, dark mode, keyboard) and document
