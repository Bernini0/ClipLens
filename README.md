# ClipLens

Summarizes security-camera videos, recognizes the people in them, and answers questions about them.
Everything runs locally, with FAISS as the vector database. [PLAN.md](PLAN.md) lists the build steps.

## Setup

Needs [uv](https://docs.astral.sh/uv/), ffmpeg and [Ollama](https://ollama.com).

```sh
ollama pull qwen3.5:4b        # vision: summaries and captions
ollama pull gemma4            # text: tags, time filters, answers
ollama pull nomic-embed-text  # embeddings
uv sync
```

Qwen 3.5 needs a recent Ollama. 0.40.25 works; 0.23.1 loads the model but drops its images. Use `--vision-model` or
`--text-model` to try other models.

Face recognition needs `det_10g.onnx` and `w600k_mbf.onnx`. Put them in `./weights`, or
point `$CLIPLENS_WEIGHTS` at their folder. They are not in git.

## Web app

```sh
uv run cliplens serve
```

This opens <http://localhost:8321>. Add videos, browse footage by day, ask questions, and name the faces
it does not know. Videos added there are copied into `./data/uploads`. The server only answers this
computer, because it has no login. `--port` changes the port. [FRONTEND_PLAN.md](FRONTEND_PLAN.md) lists
the build steps.

**Watch a folder** on the Footage page picks a folder. Each video that arrives there while the app runs is
summarized automatically, about five seconds after it is completely written. Videos that arrived while the
app was closed are added at the next start. Subfolders are not watched, and the files stay where they are.

**Take photos** on the People page enrolls someone with this computer's camera: straight, left and right.
Each photo is checked at once for a single face turned the right way.

## Command line

```sh
# Try search without any video
uv run cliplens import examples/sample_clips.json
uv run cliplens search "did anyone take a package?"

# Summarize a video
uv run cliplens process clip.mp4 --camera cam1 --room front_door --start 2026-12-23T09:00:00

# Personalize: enroll from photos, or name a face found in a video
uv run cliplens people enroll Alice alice1.jpg alice2.jpg
uv run cliplens faces list
uv run cliplens faces name 5cae1d948b60 Alice
```

Naming a face enrolls it, resolves its look-alikes, and makes the earlier clips searchable by that name.
The earlier summaries keep their wording; run `process` again with the same `--clip-id` to rewrite one.

Add `--help` after a command for its options. Data is stored in `./data`,
which git ignores because it holds face embeddings and crops.

From Python:

```python
from pathlib import Path
from cliplens.app import ClipLens

app = ClipLens()
clip, summary, pending = app.process_video(Path("clip.mp4"), camera="cam1")
print(app.search("who came to the door?").answer)
```

## Logs

`cliplens serve` prints what it is doing: videos, faces, model calls and searches. For each face it says
who it was taken for and why:

```
Face 3.0-5.7s: Alice (best similarity 0.64, needs 0.40; 15 of 32 views clear, widest 84 px): matches Alice
```

`data/logs/cliplens.log` always has every detail, including each face view and the prompts and answers of
the models. `cliplens -v serve` prints that too. The file holds names and summaries, so look through it
before sharing it.

## How it works

1. **Frames**: ffmpeg samples 8 to 32 frames, more for long or busy clips.
2. **People**: SCRFD finds faces, ArcFace embeds them, FAISS matches them to enrolled people. Extra
   images between the sampled frames let it follow a face, so someone recognized from the front keeps
   the name in profile. A face never seen clearly is not counted as a new person.
3. **Summary**: the vision model sees all frames in one call, with the recognized names.
   `--two-stage` captions frames first, then summarizes the captions.
4. **Tags**: mapped onto a fixed vocabulary by alias, then by embedding similarity.
5. **Search**: camera, room and time filters, then FAISS and BM25 fused by rank, then an answer that
   cites clip ids.

## Limits

- No audio.
- One process at a time per data folder, so stop the web app before changing clips or people from the command line.
- The list of videos being processed is lost when the web app stops. Finished clips are kept.
- FAISS search is exact, which is fine up to hundreds of thousands of clips.
- Check the license of the face weights before any commercial use: InsightFace releases its pretrained
  models for non-commercial research only.

## Tests

```sh
uv run pytest
```

The tests need ffmpeg, but not Ollama or the face weights.
