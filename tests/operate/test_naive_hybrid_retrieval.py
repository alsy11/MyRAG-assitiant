"""bm25_rrf fuses keyword-only chunks into the naive query context.

Pins the hybrid branch end to end through ``naive_query``: with a query whose
distinctive term only the keyword (FTS5 BM25) branch can find, the fused
context must contain the keyword-only chunk — and therefore the answer's
citations can carry it — while the ``vector`` strategy must not. Also pins
the one-shot query-time rebuild that makes a workspace predating the feature
searchable without a re-ingest.

The scaffolding mirrors test_operate_answer_postprocess.py: fake vector DB,
real SQLite FTS index, fake chunk store, stub LLM that records the system
prompt it was handed (the prompt embeds the retrieved chunks).
"""

from __future__ import annotations

import pytest

from lightrag.base import QueryParam
from lightrag.keyword_fts import KeywordFTSIndex
from lightrag.operate import naive_query
from lightrag.utils import Tokenizer

pytestmark = pytest.mark.offline

QUERY = "马头墙的防火原理是什么"

VECTOR_CHUNK = {
    "id": "doc1-chunk-001",
    "content": "徽州民居布局讲究风水与采光，天井四面围合。",
    "file_path": "architecture.md",
}

# In the chunk store and the FTS index, but never returned by the vector DB:
# only the keyword branch can bring it into the context.
KEYWORD_ONLY_CHUNK = {
    "_id": "doc2-chunk-001",
    "content": "马头墙是徽派建筑的山墙形式，防火原理在于封火山墙阻断火势蔓延。",
    "file_path": "firewall.md",
}


class _CharTokenizer:
    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


class _ChunksVDB:
    cosine_better_than_threshold = 0.0

    async def query(self, *_args, **_kwargs):
        return [dict(VECTOR_CHUNK)]


class _TextChunks:
    """Fake chunk store: enough of the KV surface for the hybrid branch."""

    def __init__(self, rows: dict[str, dict]):
        self._rows = dict(rows)
        self.global_config = {}

    async def get_by_ids(self, ids):
        return [self._rows.get(i) for i in ids]

    async def is_empty(self):
        return not self._rows

    async def iter_rows(self, *, page_size: int = 200):
        for chunk_id, row in self._rows.items():
            yield {"_id": chunk_id, **row}


def _config(seen: dict) -> dict:
    async def query_model(*_args, system_prompt=None, **_kwargs):
        seen["sys_prompt"] = system_prompt or ""
        return "answer"

    return {
        "tokenizer": Tokenizer("fake", _CharTokenizer()),
        "role_llm_funcs": {"query": query_model},
        "addon_params": {"language": "en"},
        "min_rerank_score": 0.0,
        "max_total_tokens": 30000,
        "related_chunk_number": 1,
        "kg_chunk_pick_method": "WEIGHT",
    }


def _chunk_store_rows() -> dict[str, dict]:
    return {
        VECTOR_CHUNK["id"]: {
            "content": VECTOR_CHUNK["content"],
            "file_path": VECTOR_CHUNK["file_path"],
        },
        KEYWORD_ONLY_CHUNK["_id"]: {
            "content": KEYWORD_ONLY_CHUNK["content"],
            "file_path": KEYWORD_ONLY_CHUNK["file_path"],
        },
    }


async def _run_query(tmp_path, strategy: str, seen: dict, fts_index=None):
    if fts_index is None:
        fts_index = KeywordFTSIndex(str(tmp_path / "fts.db"))
        fts_index.rebuild(
            [
                {"_id": cid, **row}
                for cid, row in _chunk_store_rows().items()
            ]
        )
    return await naive_query(
        QUERY,
        _ChunksVDB(),
        QueryParam(
            mode="naive",
            enable_rerank=False,
            stream=False,
            retrieval_strategy=strategy,
        ),
        _config(seen),
        text_chunks_db=_TextChunks(_chunk_store_rows()),
        fts_index=fts_index,
    )


@pytest.mark.asyncio
async def test_hybrid_fuses_keyword_only_chunk_into_context(tmp_path):
    seen: dict = {}
    result = await _run_query(tmp_path, "bm25_rrf", seen)

    assert result is not None
    # The keyword-only chunk reaches the rendered prompt ...
    assert "封火山墙" in seen["sys_prompt"]
    # ... next to the vector chunk, and the strategy is recorded.
    assert VECTOR_CHUNK["content"] in seen["sys_prompt"]
    info = result.raw_data["metadata"]["processing_info"]
    assert info["retrieval_strategy"] == "bm25_rrf"
    assert info["vector_chunk_count"] == 1
    assert info["keyword_chunk_count"] >= 1


@pytest.mark.asyncio
async def test_vector_strategy_excludes_keyword_only_chunk(tmp_path):
    seen: dict = {}
    result = await _run_query(tmp_path, "vector", seen)

    assert result is not None
    assert VECTOR_CHUNK["content"] in seen["sys_prompt"]
    assert "封火山墙" not in seen["sys_prompt"]
    info = result.raw_data["metadata"]["processing_info"]
    assert info["retrieval_strategy"] == "vector"
    assert info["keyword_chunk_count"] == 0


@pytest.mark.asyncio
async def test_hybrid_rebuilds_empty_index_once_from_chunk_store(tmp_path):
    """A workspace predating the feature is searchable without a re-ingest."""
    seen: dict = {}
    empty_index = KeywordFTSIndex(str(tmp_path / "fresh.db"))
    result = await _run_query(tmp_path, "bm25_rrf", seen, fts_index=empty_index)

    assert result is not None
    assert "封火山墙" in seen["sys_prompt"]
    assert empty_index.count() == 2
