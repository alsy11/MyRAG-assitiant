import json

import pytest

from lightrag.graph_entity_validation import (
    _is_unambiguous_source_name,
    _parse_response,
    cache_path,
    cached_corrections,
    validate_document_names,
)

pytestmark = pytest.mark.offline


def test_response_requires_both_names_and_verbatim_evidence():
    names = {"青龙", "青龙偃月刀", "关羽"}
    text = "关羽手持青龙偃月刀。"
    accepted = _parse_response(
        '{"corrections":[{"candidate":"青龙","canonical":"青龙偃月刀",'
        '"entity_type":"WEAPON","evidence":"关羽手持青龙偃月刀。"}]}',
        names,
        {"青龙"},
        text,
    )
    assert accepted["青龙"]["canonical"] == "青龙偃月刀"
    rejected = _parse_response(
        '{"corrections":[{"candidate":"二人","canonical":"关羽",'
        '"evidence":"关羽手持青龙偃月刀。"}]}',
        names | {"二人"},
        {"二人"},
        text,
    )
    assert rejected == {}


def test_source_rule_rejects_ambiguous_and_standalone_short_names():
    names = {"青龙", "青龙偃月刀", "云长", "张", "张飞", "黄巾", "黄巾军"}
    pairs = {("青龙", "云长"), ("张", "张飞"), ("黄巾", "黄巾军")}
    assert _is_unambiguous_source_name(
        "青龙", "青龙偃月刀", names, pairs,
        "云长造青龙偃月刀。",
    ) is True
    assert _is_unambiguous_source_name("张", "张飞", names, pairs, "张飞与张某交战。") is False
    assert _is_unambiguous_source_name("黄巾", "黄巾军", names, pairs, "黄巾军出现。黄巾再起。") is False


@pytest.mark.asyncio
async def test_validation_cache_is_content_and_document_scoped(tmp_path):
    calls = []

    async def llm(prompt, **kwargs):
        calls.append(prompt)
        return '{"corrections":[]}'

    class Rag:
        working_dir = str(tmp_path)
        workspace = "test"
        @staticmethod
        async def llm_model_func(prompt, **kwargs):
            return await llm(prompt, **kwargs)

    rag = Rag()
    first = await validate_document_names(
        rag, "doc-a", {"甲甲", "甲甲乙"}, {("甲甲", "甲甲乙")}, "甲甲乙刀。",
        short_names={"甲甲"},
    )
    second = await validate_document_names(
        rag, "doc-a", {"甲甲", "甲甲乙"}, {("甲甲", "甲甲乙")}, "甲甲乙刀。",
        short_names={"甲甲"},
    )
    assert first["status"] == "updated"
    assert second["status"] == "cached"
    assert len(calls) == 1
    assert cached_corrections(str(tmp_path), "test", "doc-a", "甲甲乙刀。") == {}
    assert cache_path(str(tmp_path), "test", "doc-a", first["fingerprint"]).is_file()
    assert json.loads(cache_path(str(tmp_path), "test", "doc-a", first["fingerprint"]).read_text())
