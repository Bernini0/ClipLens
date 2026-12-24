"""Command line interface."""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import webbrowser
from datetime import datetime
from pathlib import Path

from . import logs
from .app import ClipLens
from .config import ModelOptions, Paths, SearchOptions, Settings, SummarizeOptions
from .frames import FrameError
from .llm import LlmError


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = _settings(args)
    # Commands print their own results; the server has nothing else to show what it is doing.
    level = logging.INFO if args.run is _serve else logging.WARNING
    logs.setup(settings.paths.log_file, logging.DEBUG if args.verbose else level)
    try:
        args.run(ClipLens(settings), args)
    except (LlmError, FrameError, OSError, ValueError, KeyError) as e:
        message = e.args[0] if isinstance(e, KeyError) and e.args else e
        print(f"error: {message}", file=sys.stderr)
        return 1
    return 0


def _process(app: ClipLens, args: argparse.Namespace) -> None:
    clip, summary, pending = app.process_video(
        args.video,
        camera=args.camera,
        room=args.room,
        start=args.start,
        clip_id=args.clip_id,
        recognize_faces=not args.no_faces,
    )
    print(f"{clip.title}\n{clip.summary}\n")
    print(f"clip:    {clip.clip_id}")
    print(f"start:   {clip.timestamp_start}" + ("" if args.start else "  (file date; set with --start)"))
    print(f"people:  {', '.join(clip.known_persons) or '-'}, {clip.unknown_person_count} unidentified")
    print(f"tags:    {', '.join(clip.tags) or '-'}")
    print(f"timing:  {', '.join(f'{k} {v / 1000:.1f}s' for k, v in summary.timings_ms.items())}")
    if pending:
        print("\nUnidentified faces (name one with `faces name ID NAME`):")
        for face in pending:
            print(f"  {face.id}  {face.crop_path}")


def _search(app: ClipLens, args: argparse.Namespace) -> None:
    result = app.search(" ".join(args.query))
    if result.answer:
        print(result.answer)
    if result.filters:
        print(f"\nfilters: {', '.join(f'{k}={v}' for k, v in result.filters.items())}")
    if result.hits:
        print("\nRetrieved clips (* = cited):")
    for hit in result.hits:
        mark = "*" if hit.clip.clip_id in result.cited_clip_ids else " "
        cosine = f"{hit.vector_score:.2f}" if hit.vector_score is not None else "-"
        keyword = f"{hit.bm25_score:.2f}" if hit.bm25_score is not None else "-"
        print(f"{mark} {hit.clip.clip_id}  cosine={cosine} bm25={keyword}")
        print(f"    {hit.clip.title or hit.clip.summary[:90]}")


def _clips(app: ClipLens, args: argparse.Namespace) -> None:
    for clip in app.clips():
        print(f"{clip.clip_id}  {clip.title or clip.summary[:60]}  [{', '.join(clip.tags)}]")


def _index(app: ClipLens, args: argparse.Namespace) -> None:
    _print_update(app.update_index(rebuild=args.rebuild))


def _import(app: ClipLens, args: argparse.Namespace) -> None:
    _print_update(app.import_clips(args.file))


def _print_update(update) -> None:
    print(f"Embedded {update.embedded}, removed {update.removed}, {update.total} clips indexed")


def _people_list(app: ClipLens, args: argparse.Namespace) -> None:
    for name, count in app.faces.people.names().items():
        print(f"{name}  ({count} face{'s' * (count != 1)})")


def _people_enroll(app: ClipLens, args: argparse.Namespace) -> None:
    name, added, skipped = app.enroll_person(args.name, args.images)
    print(f"Enrolled {added} face(s) for {name}")
    for path in skipped:
        print(f"  no face found in {path}")


def _people_remove(app: ClipLens, args: argparse.Namespace) -> None:
    count = app.remove_person(args.name)
    if not count:
        raise ValueError(f"Nobody named {args.name} is enrolled")
    print(f"Removed {args.name} ({count} face(s))")


def _faces_list(app: ClipLens, args: argparse.Namespace) -> None:
    for face in app.faces.pending.list():
        print(f"{face.id}  {face.clip_id} @ {face.timestamp:.1f}s  {face.crop_path}")


def _faces_name(app: ClipLens, args: argparse.Namespace) -> None:
    name, clips = app.name_face(args.id, args.name)
    print(f"Enrolled {name}")
    if clips:
        print(f"Also added to: {', '.join(clips)}")


def _faces_delete(app: ClipLens, args: argparse.Namespace) -> None:
    print(f"Deleted {app.delete_faces(args.ids)} face(s)")


def _serve(app: ClipLens, args: argparse.Namespace) -> None:
    import uvicorn

    from .web.server import create_server

    url = f"http://localhost:{args.port}"
    server = create_server(app)
    print(f"ClipLens is running at {url} (Ctrl-C to stop)")
    print(f"Full log: {app.settings.paths.log_file}")
    if not args.no_browser:
        threading.Timer(1, webbrowser.open, [url]).start()
    uvicorn.run(server, host="127.0.0.1", port=args.port, log_level="warning")


def _settings(args: argparse.Namespace) -> Settings:
    defaults = ModelOptions()
    return Settings(
        models=ModelOptions(
            vision_model=args.vision_model or defaults.vision_model,
            text_model=args.text_model or defaults.text_model,
        ),
        summarize=SummarizeOptions(
            single_pass=not getattr(args, "two_stage", False),
            fixed_fps=getattr(args, "fps", 0.0),
            max_frames=getattr(args, "max_frames", SummarizeOptions.max_frames),
            min_frames=min(
                SummarizeOptions.min_frames, getattr(args, "max_frames", SummarizeOptions.max_frames)
            ),
        ),
        search=SearchOptions(
            top_k=getattr(args, "top_k", SearchOptions.top_k),
            sort_by_time=getattr(args, "by_time", False),
            use_query_rewrite=not getattr(args, "no_rewrite", False),
            use_answer_composition=not getattr(args, "no_answer", False),
        ),
        paths=Paths(args.data) if args.data else Paths(),
    )


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cliplens", description=__doc__)
    parser.add_argument("--data", type=Path, help="data folder (default: ./data in the project)")
    parser.add_argument("--vision-model", help="Ollama model for frames")
    parser.add_argument("--text-model", help="Ollama model for tags, filters and answers")
    parser.add_argument("-v", "--verbose", action="store_true", help="show every detail")
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    p = commands.add_parser("process", help="summarize and index a video, image, or folder of frames")
    p.add_argument("video", type=Path)
    p.add_argument("--camera", default="", help="camera id, e.g. cam1")
    p.add_argument("--room", default="", help="room id, e.g. front_door")
    p.add_argument("--start", type=datetime.fromisoformat, help="recording start, e.g. 2026-03-06T10:20:00")
    p.add_argument("--clip-id", default="", help="reuse an id to replace that clip")
    p.add_argument("--two-stage", action="store_true", help="caption frames first, then summarize")
    p.add_argument("--fps", type=float, default=0.0, help="sample at this exact rate")
    p.add_argument("--max-frames", type=_positive_int, default=SummarizeOptions.max_frames)
    p.add_argument("--no-faces", action="store_true", help="skip face recognition")
    p.set_defaults(run=_process)

    p = commands.add_parser("search", help="ask a question about the indexed clips")
    p.add_argument("query", nargs="+")
    p.add_argument("--top-k", type=_positive_int, default=SearchOptions.top_k)
    p.add_argument("--by-time", action="store_true", help="list hits in time order")
    p.add_argument("--no-rewrite", action="store_true", help="skip query expansion")
    p.add_argument("--no-answer", action="store_true", help="only list clips")
    p.set_defaults(run=_search)

    p = commands.add_parser("serve", help="open the web app")
    p.add_argument("--port", type=int, default=8321)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    p.set_defaults(run=_serve)

    commands.add_parser("clips", help="list clips").set_defaults(run=_clips)

    p = commands.add_parser("index", help="bring the search index up to date")
    p.add_argument("--rebuild", action="store_true")
    p.set_defaults(run=_index)

    p = commands.add_parser("import", help="add clips from a summaries JSON file")
    p.add_argument("file", type=Path)
    p.set_defaults(run=_import)

    people = commands.add_parser("people", help="manage known people").add_subparsers(
        required=True, metavar="ACTION"
    )
    people.add_parser("list").set_defaults(run=_people_list)
    p = people.add_parser("enroll", help="add face photos of a person")
    p.add_argument("name")
    p.add_argument("images", type=Path, nargs="+")
    p.set_defaults(run=_people_enroll)
    p = people.add_parser("remove")
    p.add_argument("name")
    p.set_defaults(run=_people_remove)

    faces = commands.add_parser("faces", help="review unidentified faces").add_subparsers(
        required=True, metavar="ACTION"
    )
    faces.add_parser("list").set_defaults(run=_faces_list)
    p = faces.add_parser("name", help="name a face, and look-alikes with it")
    p.add_argument("id")
    p.add_argument("name")
    p.set_defaults(run=_faces_name)
    p = faces.add_parser("delete")
    p.add_argument("ids", nargs="+")
    p.set_defaults(run=_faces_delete)
    return parser


if __name__ == "__main__":
    sys.exit(main())
