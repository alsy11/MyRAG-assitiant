import asyncio
from types import SimpleNamespace

import pytest

from lightrag.graph_scope import (
    GraphDocumentNotFoundError,
    GraphDocumentNotReadyError,
    get_document_graph,
    search_document_labels,
)
from lightrag.graph_summary import resolve_aliases, summarize_graph
from lightrag.graph_display import source_grounded_relation


def test_source_grounded_relation_labels_only_verbatim_relations():
    text = "刘备与关羽结为兄弟。关羽使用青龙偃月刀。张飞和赵云同在军中。"
    kinship = source_grounded_relation(text, "刘备", "关羽")
    assert kinship == {
        "relation_label_zh": "结义兄弟",
        "relation_evidence": "刘备与关羽结为兄弟。",
        "relation_source": "刘备",
        "relation_target": "关羽",
        "relation_basis": "explicit",
        "relation_symmetric": True,
    }
    weapon = source_grounded_relation(text, "关羽", "青龙偃月刀")
    assert weapon["relation_label_zh"] == "使用"
    assert weapon["relation_source"] == "关羽"
    assert weapon["relation_target"] == "青龙偃月刀"
    assert weapon["relation_evidence"] == "关羽使用青龙偃月刀。"
    assert source_grounded_relation(text, "张飞", "赵云") is None


def test_source_grounded_relation_accepts_verified_aliases():
    text = "玄德与云长结为兄弟。"
    result = source_grounded_relation(
        text,
        "刘备",
        "关羽",
        {"玄德": "刘备", "云长": "关羽"},
    )
    assert result["relation_evidence"] == text
    assert {result["relation_source"], result["relation_target"]} == {"刘备", "关羽"}
    assert result["relation_symmetric"] is True


def test_named_weapon_usage_is_an_explicitly_marked_contextual_inference():
    text = "云长造青龙偃月刀，又名冷艳锯。云长舞动大刀，纵马飞迎。"
    result = source_grounded_relation(
        text,
        "关羽",
        "青龙偃月刀",
        {"云长": "关羽"},
    )
    assert result["relation_label_zh"] == "使用"
    assert result["relation_basis"] == "inferred"
    assert result["relation_symmetric"] is False
    assert result["relation_source"] == "关羽"
    assert result["relation_target"] == "青龙偃月刀"
    assert result["relation_evidence"].splitlines() == [
        "云长造青龙偃月刀，又名冷艳锯。",
        "云长舞动大刀，纵马飞迎。",
    ]
from lightrag.graph_display import (
    alias_evidence_excerpt,
    clean_chinese_description,
    decorate_unscoped_graph,
    entity_type_zh,
    is_chinese_display_name,
    source_excerpt,
    source_language,
)
from lightrag.utils import make_relation_chunk_key

pytestmark = pytest.mark.offline


class Store:
    def __init__(self, rows):
        self.rows = rows

    async def get_by_id(self, key):
        return self.rows.get(key)

    async def get_by_ids(self, keys):
        return [self.rows.get(key) for key in keys]


class Graph:
    async def get_nodes_batch(self, keys):
        return {
            key: {"source_id": source, "description": "merged", "entity_type": "person"}
            for key, source in {"A": "c1", "B": "c1<SEP>c2", "Z": "c2"}.items()
            if key in keys
        }

    async def get_edges_batch(self, pairs):
        return {
            (p["src"], p["tgt"]): {
                "source_id": "c1",
                "description": "edge",
                "keywords": "knows",
            }
            for p in pairs
        }


def make_rag():
    return SimpleNamespace(
        doc_status=Store(
            {
                "one": {"status": "processed", "chunks_list": ["c1"]},
                "pending": {"status": "pending"},
            }
        ),
        full_entities=Store({"one": {"entity_names": ["A", "B", "Z"]}}),
        full_relations=Store({"one": {"relation_pairs": [["A", "B"], ["B", "Z"]]}}),
        full_docs=Store({"one": {"content": "A met B. A与B同行。"}}),
        entity_chunks=Store(
            {
                "A": {"chunk_ids": ["c1"]},
                "B": {"chunk_ids": ["c1", "c2"]},
                "Z": {"chunk_ids": ["c2"]},
            }
        ),
        relation_chunks=Store(
            {
                make_relation_chunk_key("A", "B"): {"chunk_ids": ["c1"]},
                make_relation_chunk_key("B", "Z"): {"chunk_ids": ["c2"]},
            }
        ),
        chunk_entity_relation_graph=Graph(),
    )


def test_scoped_graph_filters_before_traversal_and_hides_shared_descriptions():
    rag = make_rag()
    graph = asyncio.run(get_document_graph(rag, "one", "A", 3, 10))
    assert {node.id for node in graph.nodes} == {"A", "B"}
    assert {(edge.source, edge.target) for edge in graph.edges} == {("A", "B")}
    assert (
        next(node for node in graph.nodes if node.id == "A").properties["description"]
        == "merged"
    )
    assert (
        "description"
        not in next(node for node in graph.nodes if node.id == "B").properties
    )
    assert graph.edges[0].properties["keywords"] == "knows"
    node_a = next(node for node in graph.nodes if node.id == "A")
    assert node_a.properties["entity_type_zh"] == "人物"
    assert node_a.properties["source_excerpt"] == "A与B同行。"
    assert node_a.properties["source_excerpt_language"] == "zh"
    assert node_a.properties["description_zh"] == "A与B同行。"
    assert node_a.properties["description_zh_source"] == "source_excerpt"
    assert asyncio.run(search_document_labels(rag, "one", "", 10)) == ["A", "B"]
    assert not asyncio.run(get_document_graph(rag, "one", "Z", 3, 10)).nodes
    focused = asyncio.run(get_document_graph(rag, "one", "B", 3, 10, "summary"))
    assert {node.id for node in focused.nodes} == {"A", "B"}
    assert {(edge.source, edge.target) for edge in focused.edges} == {("A", "B")}
    assert not asyncio.run(get_document_graph(rag, "one", "Z", 3, 10, "summary")).nodes


@pytest.mark.parametrize(
    "doc_id, error",
    [("missing", GraphDocumentNotFoundError), ("pending", GraphDocumentNotReadyError)],
)
def test_unavailable_document_never_falls_back_to_global(doc_id, error):
    with pytest.raises(error):
        asyncio.run(get_document_graph(make_rag(), doc_id, "*", 3, 10))


def test_summary_uses_source_evidence_and_excludes_isolates():
    names = {"Alice", "Bob", "Carol", "Missing", "Isolated"}
    pairs = {("Alice", "Bob"), ("Bob", "Carol"), ("Carol", "Missing")}
    selected, edges = summarize_graph(
        names, pairs, "Alice met Bob and Carol. Isolated.", limit=3
    )
    assert set(selected) == {"Alice", "Bob", "Carol"}
    assert edges == {("Alice", "Bob"), ("Bob", "Carol")}
    focused, _ = summarize_graph(
        names, pairs, "Alice met Bob and Carol.", "Alice", 30, 1
    )
    assert set(focused) == {"Alice", "Bob"}


def test_aliases_require_explicit_and_unambiguous_source_evidence():
    names = {"刘备", "玄德", "关羽", "云长", "张飞", "翼德"}
    text = "姓刘，名备，字玄德。吾姓关，名羽，字长生，后改云长。张飞与翼德同行。"
    assert resolve_aliases(names, text) == {"玄德": "刘备", "云长": "关羽"}
    ambiguous = "姓刘，名备，字玄德。姓张，名飞，字玄德。"
    assert resolve_aliases(names, ambiguous) == {}


def test_display_helpers_only_return_complete_grounded_sentences():
    assert entity_type_zh("natural_object") == "自然物"
    assert entity_type_zh("unmapped category") is None
    text = "English sentence about 刘备 and 关羽. 刘备与关羽结伴同行。"
    assert source_excerpt(text, ["刘备", "关羽"]) == "刘备与关羽结伴同行。"
    assert source_language("刘备与关羽结伴同行。") == "zh"
    assert source_language("刘备 is mentioned by Guan Yu.") == "en"
    assert (
        source_excerpt(
            "A very long sentence about Alice and Bob.", ["Alice", "Bob"], max_chars=8
        )
        is None
    )


def test_clean_chinese_description_and_unscoped_graph_decoration():
    mixed = "An English generated template.<SEP>刘备是蜀汉的建立者。<SEP>刘备是蜀汉的建立者。"
    assert clean_chinese_description(mixed) == "刘备是蜀汉的建立者。"
    assert (
        clean_chinese_description("德祖(ancestral name/title)刘雄，指名为刘雄的人物。")
        is None
    )
    node = SimpleNamespace(
        id="刘备", properties={"entity_type": "person", "description": mixed}
    )
    neighbor = SimpleNamespace(id="关羽", properties={"entity_type": "person"})
    edge = SimpleNamespace(
        source="刘备", target="关羽", properties={"description": "English relation"}
    )
    graph = SimpleNamespace(nodes=[node, neighbor], edges=[edge])
    assert decorate_unscoped_graph(graph) is graph
    assert node.properties["description_zh"] == "刘备是蜀汉的建立者。"
    assert node.properties["description_zh_source"] == "stored_description"
    assert neighbor.properties["description_zh_source"] == "graph_metadata"
    assert edge.properties["description_zh"] == "图谱记录「刘备」与「关羽」存在关系。"


def test_verified_alias_sentence_supplies_node_description_without_both_names():
    text = "姓刘，名备，字玄德。玄德与关羽同行。"
    aliases = {"玄德": "刘备"}
    excerpt = alias_evidence_excerpt(text, "刘备", aliases)
    assert excerpt == "姓刘，名备，字玄德。"


def test_chinese_scoped_metadata_hides_english_labels_but_counts_real_relations():
    names = ["Zhang Jiao", "Army", "刘备"]
    pairs = [["Zhang Jiao", "Army"], ["Zhang Jiao", "刘备"]]

    class AttributedGraph:
        async def get_nodes_batch(self, keys):
            return {
                name: {
                    "source_id": "c1",
                    "entity_type": "person",
                    "description": "An English generated template",
                }
                for name in keys
            }

        async def get_edges_batch(self, requested):
            return {
                (item["src"], item["tgt"]): {
                    "source_id": "c1",
                    "description": "English relationship template",
                    "weight": 1,
                }
                for item in requested
            }

    rag = SimpleNamespace(
        doc_status=Store({"chinese": {"status": "processed", "chunks_list": ["c1"]}}),
        full_entities=Store({"chinese": {"entity_names": names}}),
        full_relations=Store({"chinese": {"relation_pairs": pairs}}),
        entity_chunks=Store({name: {"chunk_ids": ["c1"]} for name in names}),
        relation_chunks=Store(
            {make_relation_chunk_key(*pair): {"chunk_ids": ["c1"]} for pair in pairs}
        ),
        full_docs=Store({"chinese": {"content": "桃园中，刘备与关羽结为兄弟。"}}),
        chunk_entity_relation_graph=AttributedGraph(),
    )
    graph = asyncio.run(get_document_graph(rag, "chinese", "Zhang Jiao", 1, 10))
    english_node = next(node for node in graph.nodes if node.id == "Zhang Jiao")
    assert english_node.properties["description_zh"] == (
        "本文将该实体归类为「人物」，共记录2条关系，中文关联实体包括「刘备」。"
    )
    assert "Zhang" not in english_node.properties["description_zh"]
    assert "Army" not in english_node.properties["description_zh"]
    assert len(graph.edges) == 2
    assert all(
        "Zhang" not in edge.properties["description_zh"]
        and "Army" not in edge.properties["description_zh"]
        for edge in graph.edges
    )
    assert is_chinese_display_name("GPU")
    assert is_chinese_display_name("GPU设备")
    assert not is_chinese_display_name("Zhang Jiao")
