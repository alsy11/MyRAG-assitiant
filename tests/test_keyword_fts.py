"""Unit tests for the hybrid-retrieval keyword index (lightrag/keyword_fts.py).

Pins the behaviors the naive-query fusion relies on: jieba tokenization of
Chinese / mixed text, the FTS5 rebuild-from-snapshot semantics (a rebuild
removes chunks that are no longer in the snapshot, which is what document
deletion sync depends on), search against a missing table, and the reciprocal
rank fusion math.
"""

from __future__ import annotations

import os

import pytest

from lightrag.keyword_fts import (
    KeywordFTSIndex,
    _fts_query_expr,
    fts_db_path,
    rrf_fuse,
    tokenize,
)

pytestmark = pytest.mark.offline

CHUNKS = [
    {
        "_id": "doc1-chunk-001",
        "content": "武汉大学位于湖北省武汉市，校园内有樱花大道与老斋舍。",
        "file_path": "campus.md",
    },
    {
        "_id": "doc1-chunk-002",
        "content": "开源软件课程讲授 Git 版本控制、开源许可证与协作开发。",
        "file_path": "course.md",
    },
    {
        "_id": "doc2-chunk-001",
        "content": "混合检索使用 BM25 算法与 RRF 融合，SQLite FTS5 提供全文索引。",
        "file_path": "hybrid.md",
    },
]


@pytest.fixture
def index(tmp_path) -> KeywordFTSIndex:
    idx = KeywordFTSIndex(str(tmp_path / "fts.db"))
    assert idx.rebuild(CHUNKS) == len(CHUNKS)
    return idx


def test_tokenize_keeps_ascii_runs_and_chinese_terms():
    tokens = tokenize("武汉大学的RAG课程与SQLite FTS5全文索引")
    # ASCII runs are kept whole and lowercased.
    assert "rag" in tokens
    assert "sqlite" in tokens
    assert "fts5" in tokens
    # jieba cut_for_search yields the full term plus its sub-terms.
    assert "武汉大学" in tokens
    assert "全文索引" in tokens


def test_fts_query_expr_escapes_quotes():
    assert _fts_query_expr(["rag", '带"引号']) == '"rag" OR "带""引号"'


def test_rebuild_and_search_finds_keyword_only_chunk(index):
    # BM25 ranks the chunk carrying the query's distinctive terms first;
    # chunks sharing only a stopword-grade term (the single char "与") may
    # still match — keyword search is a recall branch, the fusion ranks.
    hits = index.search("BM25 与 RRF 融合", top_k=5)
    assert hits[0]["chunk_id"] == "doc2-chunk-001"
    assert "doc2-chunk-001" in [h["chunk_id"] for h in hits]

    hits = index.search("武汉大学在哪里", top_k=5)
    assert hits[0]["chunk_id"] == "doc1-chunk-001"


def test_rebuild_removes_chunks_absent_from_snapshot(index):
    # Deletion sync: rebuild from the surviving chunks only.
    assert index.rebuild(CHUNKS[:2]) == 2
    assert index.search("SQLite FTS5", top_k=5) == []
    assert index.count() == 2


def test_search_missing_table_returns_empty(tmp_path):
    empty = KeywordFTSIndex(str(tmp_path / "missing.db"))
    assert empty.search("anything", top_k=5) == []
    assert empty.count() == 0


def test_fts_db_path_mirrors_file_backed_storage_layout():
    assert fts_db_path("/data/rag_storage", "") == os.path.join(
        "/data/rag_storage", "fts_keyword_index.db"
    )
    assert fts_db_path("/data/rag_storage", "kb1") == os.path.join(
        "/data/rag_storage", "kb1", "fts_keyword_index.db"
    )


def test_rrf_fuse_ranking_and_dedup():
    vector_hits = [
        {"chunk_id": "a", "content": "A"},
        {"chunk_id": "b", "content": "B-vector"},
        {"chunk_id": "c", "content": "C"},
    ]
    keyword_hits = [
        {"chunk_id": "b", "content": "B-keyword"},
        {"chunk_id": "d", "content": "D"},
    ]
    fused = rrf_fuse(vector_hits, keyword_hits, k=60, fusion_top_k=5)
    # b appears in both branches and must outrank every single-branch hit;
    # a (vector rank 1) beats d (keyword rank 2) beats c (vector rank 3).
    assert [h["chunk_id"] for h in fused] == ["b", "a", "d", "c"]
    # The shared chunk keeps the vector branch's dict.
    assert fused[0]["content"] == "B-vector"


def test_rrf_fuse_truncates_to_fusion_top_k():
    vector_hits = [{"chunk_id": f"v{i}"} for i in range(10)]
    fused = rrf_fuse(vector_hits, [], k=60, fusion_top_k=5)
    assert [h["chunk_id"] for h in fused] == [f"v{i}" for i in range(5)]


def test_rrf_fuse_ignores_hits_without_chunk_id():
    fused = rrf_fuse([{"chunk_id": "a"}], [{"no_id": True}], k=60, fusion_top_k=5)
    assert [h["chunk_id"] for h in fused] == ["a"]
