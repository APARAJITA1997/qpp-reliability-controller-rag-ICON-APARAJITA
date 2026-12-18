import numpy as np

from qpp_rag.kg import KGExpander, SimpleExtractor, build_cooccurrence_graph, fused_scores

TEXTS = [
    "aspirin reduces fever and pain",
    "aspirin reduces fever in children",
    "fever and pain are common",
    "aspirin rarely appears with unrelated words far away from fever",
]


def test_graph_keeps_edges_seen_twice():
    g = build_cooccurrence_graph(TEXTS, SimpleExtractor(), window=5, min_count=2)
    assert g.has_edge("aspirin", "reduces")
    assert g.has_edge("aspirin", "fever")
    assert g["aspirin"]["fever"]["weight"] == 2
    assert not g.has_edge("children", "aspirin")  # seen once only


def test_window_limits_cooccurrence():
    g = build_cooccurrence_graph(["alpha bbb ccc ddd eee omega"] * 2, SimpleExtractor(), window=5, min_count=2)
    assert not g.has_edge("alpha", "omega")  # five positions apart
    assert g.has_edge("alpha", "eee")


def test_expansion_limits_neighbours():
    g = build_cooccurrence_graph(TEXTS, SimpleExtractor(), window=5, min_count=2)
    exp = KGExpander(g, SimpleExtractor(), max_neighbours=1)
    assert exp.match("does aspirin help") == ["aspirin"]
    q_exp, added = exp.expand("does aspirin help")
    assert len(added) == 1 and q_exp.startswith("does aspirin help ")
    assert exp.match("nothing relevant here") == []


def test_fused_scores_weighting():
    q, qe = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    p = np.array([[1.0, 0.0], [0.0, 1.0]])
    np.testing.assert_allclose(fused_scores(q, qe, p, 0.7), [0.7, 0.3])
