import hashlib

import numpy as np

from qpp_rag.controller import UnifiedController
from qpp_rag.features import FEATURE_NAMES, CorpusStats, FeatureExtractor
from qpp_rag.kg import KGExpander, SimpleExtractor, build_cooccurrence_graph
from qpp_rag.pipeline import run_query


def fake_embedder(texts):
    """Deterministic bag-of-words embedding, for tests without model downloads."""
    out = np.zeros((len(texts), 64))
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)


PASSAGES = {
    "p1": "aspirin reduces fever and pain",
    "p2": "aspirin reduces fever in children",
    "p3": "fever and pain are common",
    "p4": "the weather is sunny today",
}


def test_feature_vector_has_13_finite_values():
    stats = CorpusStats.from_texts(PASSAGES.values())
    fx = FeatureExtractor(fake_embedder, stats, pool_size=3)
    feats = fx.extract("does aspirin reduce fever", list(PASSAGES.values()), [3.0, 2.0, 0.5, -1.0])
    assert list(feats) == FEATURE_NAMES
    assert all(np.isfinite(v) for v in feats.values())
    assert feats["query_length"] == 4
    assert feats["mean_sim"] <= feats["max_sim"]


def _cfg():
    return {"kg": {"alpha": 0.7}, "baseline_depth": 2}


def test_three_systems():
    graph = build_cooccurrence_graph(list(PASSAGES.values()) * 2, SimpleExtractor(), 5, 2)
    expander = KGExpander(graph, SimpleExtractor(), 5)
    pids = ["p4", "p3", "p2", "p1"]
    base = run_query("baseline", "aspirin fever", pids, PASSAGES, cfg=_cfg(), embedder=fake_embedder)
    assert base["ranking"] == pids and base["context"] == ["p4", "p3"] and base["prompt"] == "baseline"

    kg = run_query("kg_rag", "aspirin fever", pids, PASSAGES, cfg=_cfg(), embedder=fake_embedder, expander=expander)
    assert kg["expanded"] and kg["ranking"][0] != "p4"

    ctrl = UnifiedController({
        "depth": {"low": 4, "mid": 3, "high": 2},
        "weight": {"low": 0.25, "mid": 0.55, "high": 0.80},
    })
    ctrl.y_min, ctrl.y_max, ctrl.tau1, ctrl.tau2 = 0.0, 1.0, 0.33, 0.66
    ctrl.score = lambda X: np.array([0.1])  # a query predicted to retrieve poorly
    out = run_query("qpp_kg_rag", "aspirin fever", pids, PASSAGES, cfg=_cfg(), embedder=fake_embedder,
                    expander=expander, controller=ctrl, features=np.zeros(13))
    assert (out["regime"], out["k"], out["g"], out["prompt"]) == ("low", 4, 1, "low")
    assert len(out["context"]) == 4
