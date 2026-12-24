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
- [x] **2. Prepare the core for a server**
  - [x] 2a. Progress callback from the summarizer
  - [x] 2b. Delete a clip with its faces and files
  - [x] 2c. Thumbnails, and browser-playable copies of AVI, MKV and WMV
  - [x] 2d. Locking, so a search and a finishing job cannot corrupt each other
- [x] **3. HTTP API and `cliplens serve`**
  - [x] 3a. Clips, media and search
  - [x] 3b. Upload and background jobs, with retry
  - [x] 3c. People and faces
  - [x] 3d. Host and origin checks
- [x] **4. Footage and clip screens**
- [x] **5. Ask and answer**
- [x] **6. Add video and progress**
- [x] **7. People screen**
- [x] **8. Check in a real browser** (desktop, phone width, dark mode, keyboard) and document
- [x] **9. Watch a folder**
  - [x] 9a. Watcher: wait until a new video is completely written, then queue it once, also across restarts
  - [x] 9b. Folder picker and watch status on Footage
- [ ] **10. Take photos of a person**
  - [ ] 10a. Check each photo on the server: one face, turned the right way
  - [ ] 10b. Camera dialog on People: straight, left, right
