"""Options and on-disk locations."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _default_weights_dir() -> Path:
    return Path(os.environ.get("CLIPLENS_WEIGHTS") or PROJECT_ROOT / "weights")


@dataclass
class ModelOptions:
    ollama_url: str = field(
        default_factory=lambda: os.environ.get("CLIPLENS_OLLAMA", "http://localhost:11434")
    )
    vision_model: str = "qwen3.5:4b"
    # Cited the right clips more reliably than qwen3.5:4b on the sample questions.
    text_model: str = "gemma4"
    embedding_model: str = "nomic-embed-text"
    # Hybrid-thinking models spend the small token budgets below on reasoning, so off by default.
    enable_thinking: bool = False
    timeout_seconds: float = 600.0


@dataclass
class SummarizeOptions:
    single_pass: bool = True
    frames_per_prompt: int = 4
    frame_max_side: int = 672
    min_frames: int = 8
    max_frames: int = 32
    frames_per_minute: float = 4.0
    # > 0 samples at exactly this rate and ignores the three settings above.
    fixed_fps: float = 0.0
    caption_max_tokens: int = 80
    summary_max_tokens: int = 256
    generate_tags: bool = True
    tags_max_tokens: int = 64
    max_tags: int = 8
    temperature: float = 0.1
    # Extra images searched for faces between the sampled frames: how dense, and how many at most.
    # Each costs about 0.1 s.
    face_scan_fps: float = 10.0
    face_scan_images: int = 180
    # "none" | "qualitative" | "normalized" | "both"
    person_prompt_format: str = "qualitative"
    unknown_cluster_threshold: float = 0.55
    known_recovery_threshold: float = 0.35
    known_recovery_margin: float = 0.06
    identity_carry_forward_seconds: float = 2.0


@dataclass
class FaceOptions:
    weights_dir: Path = field(default_factory=_default_weights_dir)
    detector_file: str = "det_10g.onnx"
    recognizer_file: str = "w600k_mbf.onnx"
    confidence_threshold: float = 0.5
    similarity_threshold: float = 0.4
    # Cosine at which naming one pending face also resolves its look-alikes.
    pending_match_threshold: float = 0.55


@dataclass
class SearchOptions:
    top_k: int = 5
    candidate_multiplier: int = 4
    score_threshold: float = 0.05
    vector_weight: float = 1.0
    bm25_weight: float = 1.0
    rrf_k: int = 60
    sort_by_time: bool = False
    use_query_rewrite: bool = True
    use_filter_extraction: bool = True
    use_answer_composition: bool = True
    utility_max_tokens: int = 100
    answer_max_tokens: int = 320
    temperature: float = 0.1
    # Tuned for unprefixed nomic-embed-text: lower values start mapping "cooking" to "kitchen".
    tag_snap_threshold: float = 0.75


@dataclass
class Paths:
    data_dir: Path = PROJECT_ROOT / "data"

    @property
    def clips_json(self) -> Path:
        return self.data_dir / "clips.json"

    @property
    def log_file(self) -> Path:
        return self.data_dir / "logs" / "cliplens.log"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def watch_json(self) -> Path:
        return self.data_dir / "watch.json"

    @property
    def media_cache_dir(self) -> Path:
        return self.data_dir / "media_cache"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def people_dir(self) -> Path:
        return self.data_dir / "people"

    @property
    def pending_dir(self) -> Path:
        return self.data_dir / "pending_faces"


@dataclass
class Settings:
    models: ModelOptions = field(default_factory=ModelOptions)
    summarize: SummarizeOptions = field(default_factory=SummarizeOptions)
    faces: FaceOptions = field(default_factory=FaceOptions)
    search: SearchOptions = field(default_factory=SearchOptions)
    paths: Paths = field(default_factory=Paths)
