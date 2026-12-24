"""Hybrid search: FAISS and BM25, fused by rank, answered with citations."""

from __future__ import annotations

import logging
import time

from ..config import SearchOptions
from ..llm import ChatModel, Embedder, LlmError
from ..models import SearchHit, SearchResult
from .answer import NO_RESULTS, cited_clips, compose_answer, rewrite_query
from .bm25 import Bm25Index, reciprocal_rank_fusion
from .filters import Filters, extract_filters
from .indexer import ClipIndex, composite_text

log = logging.getLogger(__name__)


class ClipSearcher:
    """Reads a snapshot of ``index``; make a new searcher after updating it."""

    def __init__(self, index: ClipIndex, llm: ChatModel, embedder: Embedder, options: SearchOptions):
        self._index = index
        self._llm = llm
        self._embedder = embedder
        self._options = options
        self._bm25 = Bm25Index({id: composite_text(c) for id, c in index.clips.items()})

    def search(self, query: str) -> SearchResult:
        query = query.strip()
        result = SearchResult(query=query, expanded_query=query)
        log.info("Search: %r", query)
        if not query or not self._index.vectors:
            result.answer = NO_RESULTS if query else ""
            return result
        options = self._options
        clock = time.perf_counter()

        def lap(stage: str) -> None:
            nonlocal clock
            now = time.perf_counter()
            result.timings_ms[stage] = round((now - clock) * 1000, 1)
            clock = now

        filters = Filters()
        if options.use_filter_extraction:
            filters = extract_filters(query, self._index.clips.values(), self._llm, options.utility_max_tokens)
        result.filters = filters.describe()
        lap("filters")
        allowed = {id for id, clip in self._index.clips.items() if filters.matches(clip)}
        if not allowed:
            result.answer = NO_RESULTS
            log.info("No clip passes the filters %s", result.filters)
            return result

        # Filters already narrow the candidates, and extra terms would only blur the query.
        if options.use_query_rewrite and not filters:
            try:
                result.expanded_query = rewrite_query(
                    query, self._llm, options.utility_max_tokens, options.temperature
                )
            except LlmError as e:
                log.warning("Query rewrite failed, using the original query: %s", e)
        lap("rewrite")

        result.hits = self._retrieve(result.expanded_query, allowed)
        lap("retrieval")
        log.info(
            "Filters: %s, %d of %d clips left, searched for %r",
            result.filters or "none", len(allowed), len(self._index.clips), result.expanded_query,
        )  # fmt: skip
        for hit in result.hits:
            log.info(
                "  %s (similarity %s, keywords %s)", hit.clip.clip_id,
                "-" if hit.vector_score is None else f"{hit.vector_score:.2f}",
                "-" if hit.bm25_score is None else f"{hit.bm25_score:.2f}",
            )  # fmt: skip

        clips = [hit.clip for hit in result.hits]
        if options.use_answer_composition:
            result.answer = compose_answer(
                query, clips, self._llm, options.answer_max_tokens, options.temperature
            )
            result.cited_clip_ids = cited_clips(result.answer, clips)
            lap("answer")
            log.info("Answer cites %s", ", ".join(result.cited_clip_ids) or "no clip")
        log.debug("Search timings in ms: %s", result.timings_ms)
        return result

    def _retrieve(self, query: str, allowed: set[str]) -> list[SearchHit]:
        assert self._index.vectors is not None
        options = self._options
        candidates = max(options.top_k * options.candidate_multiplier, 20)
        embedding = self._embedder.embed([query], kind="query")[0]
        by_vector = {
            hit.id: hit.score
            for hit in self._index.vectors.search(embedding, candidates, allowed)
            if hit.score >= options.score_threshold
        }
        by_keyword = {id: score for id, score in self._bm25.search(query) if id in allowed}
        vector_ids, keyword_ids = list(by_vector), list(by_keyword)
        fused = reciprocal_rank_fusion(
            [(vector_ids, options.vector_weight), (keyword_ids, options.bm25_weight)], options.rrf_k
        )
        hits = [
            SearchHit(
                clip=self._index.clips[id],
                score=score,
                vector_rank=vector_ids.index(id) if id in by_vector else None,
                vector_score=by_vector.get(id),
                bm25_rank=keyword_ids.index(id) if id in by_keyword else None,
                bm25_score=by_keyword.get(id),
            )
            for id, score in fused[: options.top_k]
        ]
        if options.sort_by_time:
            hits.sort(key=lambda h: h.clip.timestamp_start)
        return hits
