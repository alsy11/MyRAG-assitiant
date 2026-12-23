"""Document-scoped evidence and provider-failure handling."""

import pytest

from lightrag.base import QueryParam
from lightrag.keyword_fts import KeywordFTSIndex
from lightrag.operate import _naive_passages, naive_query
from lightrag.utils import Tokenizer

pytestmark = pytest.mark.offline

CHUNK = {
    "content": "刘备和关羽在桃园结义。两人共同起事。",
    "file_path": "a.txt",
    "full_doc_id": "a",
}


class Store:
    def __init__(self, rows):
        self.rows = rows

    async def get_by_ids(self, ids):
        return [self.rows.get(i) for i in ids]

    async def get_by_id(self, key):
        return self.rows.get(key)


class Vector:
    cosine_better_than_threshold = 0

    async def embedding_func(self, *args, **kwargs):
        raise TimeoutError("embedding unavailable")


class CharTokenizer:
    def encode(self, text):
        return list(map(ord, text))

    def decode(self, tokens):
        return "".join(map(chr, tokens))


def documents():
    return Store({
        "a": {"content": "刘备和关羽在桃园结义。两人共同起事。", "file_path": "a.txt"},
        "b": {"content": "刘备和关羽在另一篇文档中有不同记载。", "file_path": "b.txt"},
    })


def status():
    return Store({"a": {"chunks_list": ["a1"]}})


def chunks():
    return Store({"a1": dict(CHUNK)})


def keyword_index(tmp_path):
    index = KeywordFTSIndex(str(tmp_path / "fts.db"))
    index.rebuild([{"_id": "a1", **CHUNK}])
    return index


@pytest.mark.asyncio
async def test_embedding_failure_uses_only_scoped_source(tmp_path):
    param = QueryParam(mode="naive", retrieval_strategy="bm25_rrf", doc_id="a")
    retrieved, count, reasons = await _naive_passages(
        "刘备和关羽的关系",
        Vector(),
        param,
        chunks(),
        keyword_index(tmp_path),
        documents(),
        status(),
    )
    assert count == 0
    assert reasons == ["embedding_unavailable"]
    assert retrieved and all(c["file_path"] == "a.txt" for c in retrieved)
    assert retrieved[0]["content"] == CHUNK["content"]
    assert "桃园" in retrieved[0]["content"]


@pytest.mark.asyncio
async def test_semantic_candidates_are_scored_inside_document():
    class ScopedVector:
        cosine_better_than_threshold = 0.2

        async def embedding_func(self, *args, **kwargs):
            return [[1.0, 0.0]]

        async def get_vectors_by_ids(self, ids):
            assert ids == ["a1"]
            return {"a1": [1.0, 0.0]}

    retrieved, count, reasons = await _naive_passages(
        "完全不同的措辞",
        ScopedVector(),
        QueryParam(mode="naive", retrieval_strategy="bm25_rrf", doc_id="a"),
        Store({"a1": {"full_doc_id": "a", "content": "桃园结义", "file_path": "a.txt"}}),
        None,
        documents(),
        status(),
    )
    assert count == 1 and not reasons
    assert retrieved and retrieved[0]["content"] == "桃园结义"


@pytest.mark.asyncio
async def test_model_failure_returns_cited_source_with_degradation(tmp_path):
    async def unavailable(*args, **kwargs):
        raise TimeoutError("model unavailable")

    result = await naive_query(
        "刘备和关羽的关系",
        Vector(),
        QueryParam(mode="naive", retrieval_strategy="bm25_rrf", doc_id="a", enable_rerank=False),
        {
            "tokenizer": Tokenizer("fake", CharTokenizer()),
            "role_llm_funcs": {"query": unavailable},
            "addon_params": {"language": "en"},
        },
        text_chunks_db=chunks(),
        full_docs=documents(),
        doc_status=status(),
        fts_index=keyword_index(tmp_path),
    )
    assert result is not None and not result.llm_generated
    assert "桃园" in result.content and "[1]" in result.content
    assert "另一篇" not in result.content
    assert result.raw_data["data"]["references"][0]["file_path"] == "a.txt"
    info = result.raw_data["metadata"]["processing_info"]
    assert info["degraded"]
    assert info["degradation_reason"] == "embedding_unavailable,llm_unavailable"


def test_short_evidence_is_bounded_and_exactly_located():
    from lightrag.query_evidence import short_evidence

    original = "前言。 " + ("无关内容。" * 50) + "刘备与关羽在桃园结义，并约定同心协力。后文。"
    offset = original.index("刘备与关羽")
    passage = {
        "doc_id": "doc-a",
        "char_offset": max(0, offset - 15),
        "content": original[max(0, offset - 15):],
    }
    evidence = short_evidence("刘备和关羽的关系在哪里结义", passage, limit=160)
    assert evidence is not None
    assert len(evidence["content"]) <= 160
    assert original[evidence["char_offset"]:evidence["char_offset"] + len(evidence["content"])] == evidence["content"]
    assert "桃园结义" in evidence["content"]


def test_locate_chunk_keeps_stored_content_and_records_offset():
    from lightrag.query_evidence import locate_chunk

    document = {"content": "前言。刘备和关羽在桃园结义。后文。", "file_path": "a.txt"}
    located = locate_chunk("a", document, {"content": "刘备和关羽在桃园结义。"}, "刘备和关羽")
    assert located["content"] == "刘备和关羽在桃园结义。"
    assert located["char_offset"] == document["content"].index("刘备和关羽在桃园结义。")


def test_repeated_chunk_without_unique_context_has_no_offset():
    from lightrag.query_evidence import locate_chunk

    document = {"content": "甲。短句。乙。甲。短句。乙。", "file_path": "a.txt"}
    located = locate_chunk("a", document, {"content": "短句。"}, "无关问题")
    assert located["content"] == "短句。"
    assert "char_offset" not in located
