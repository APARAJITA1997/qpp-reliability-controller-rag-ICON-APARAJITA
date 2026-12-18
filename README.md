# QPP as a Reliability Controller for Adaptive RAG

Code for the ICON 2026 paper:

> **Query Performance Prediction as a Reliability Controller for Adaptive Retrieval-Augmented Generation: A Decision-Centric Framework**
> Aparajita Sinha and Kunal Chakma, National Institute of Technology Agartala

A single query performance prediction (QPP) regressor predicts how well
retrieval will work for a query, before generation. Its normalised score
*s(q)* sets three decisions:

| Predicted effectiveness | Retrieval depth *k(q)* | KG trigger *g(q)* | Generation weight *λ(q)* |
|---|---|---|---|
| Low: *s(q) < τ₁* | 50 | 1 if a query entity is in the graph | 0.25 (treat evidence with caution) |
| Medium: *τ₁ ≤ s(q) < τ₂* | 30 | 0 | 0.55 |
| High: *s(q) ≥ τ₂* | 20 | 0 | 0.80 (evidence is the primary source) |

*τ₁* and *τ₂* are the 33rd and 66th percentiles of the validation scores.

## Status of this code

This repository is a clean implementation of the method as described in
the paper (Sections 3–4 and Appendix A, Table 9). The settings that the
paper reports are fixed in `configs/default.yaml`. Some details are not
given in the paper; the choices made for them are listed below and marked
"not reported" in the config. Results obtained with this code may
therefore differ from the values in the paper.

### Implementation choices not specified in the paper

| Component | Choice made here | Where |
|---|---|---|
| First-stage depth | Top 100 from BM25 and from dense retrieval; their union is reranked | `retrieval.py` |
| `high_sim_count` | Passages with cosine similarity ≥ 0.5 | `features.py` |
| `rank_dropoff` | Difference between the 1st and 20th reranker scores, after a sigmoid | `features.py` |
| `emb_variance` | Mean per-dimension variance of the 20 passage embeddings | `features.py` |
| `term_overlap` | Mean share of query terms present in each passage | `features.py` |
| `query_entropy` | Entropy of query-term frequencies within the 20 passages | `features.py` |
| Clarity | KL divergence of a relevance model from the collection model (Jelinek-Mercer, λ = 0.6) | `features.py` |
| WIG, NQC | Computed on sigmoid-transformed reranker scores | `features.py` |
| IDF and collection statistics | From a random sample of up to 1M documents | `features.py` |
| Regressor hyperparameters | 300 trees, otherwise library defaults | `configs/default.yaml` |
| Model selection | Highest mean Pearson *r* in 5-fold CV over 5 seeds | `controller.py` |
| Graph nodes | spaCy entities, noun chunks and content tokens (alphabetic, not stop words, > 2 characters) | `kg.py` |
| Expansion neighbours | The neighbours with the highest co-occurrence counts | `kg.py` |
| Prompts | Wording of the low, medium, high and baseline prompts | `generation.py` |
| FaithNLI | A sentence is entailed if at least one evidence passage entails it | `evaluation/faithfulness.py` |
| LLM judge | 0–5 rubric prompt | `evaluation/faithfulness.py` |
| Tertile accuracy | Rank-based tertiles; linearly weighted Cohen's κ | `evaluation/stats.py` |
| Ablations | Without *k(q)*: *k* = 20; without *g(q)*: no expansion; without *λ(q)*: baseline prompt | `controller.py` |

## Installation

```bash
git clone https://github.com/<your-username>/qpp-reliability-controller-rag.git
cd qpp-reliability-controller-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m spacy download en_core_web_sm
# For SciFact: install scispacy and the en_core_sci_sm model,
# following https://allenai.github.io/scispacy/
```

Generation and the LLM judge use 7B-parameter models, so a GPU is needed
for those stages. Retrieval, features and the controller run on a CPU.

## Data

Datasets are not redistributed here. Each dataset goes in `data/<name>/`
in the [BEIR](https://github.com/beir-cellar/beir) format:

```
corpus.jsonl        {"_id", "title", "text"}
queries.jsonl       {"_id", "text"}
qrels/<split>.tsv   query-id, corpus-id, score (with a header row)
splits/<split>.txt  query ids for train, val and test
answers.jsonl       {"_id", "answers": [...]}   optional, for ROUGE-L
verdicts.tsv        query-id, SUPPORTS | REFUTES | NOT ENOUGH INFO   (SciFact)
```

| Dataset | Source | Test queries | Graph |
|---|---|---|---|
| MS MARCO Passage | BEIR `msmarco` | 6,980 | none (QPP validation only) |
| MS MARCO Document | [MS MARCO](https://microsoft.github.io/msmarco/), converted to the format above | 482 | corpus-derived |
| Natural Questions | BEIR `nq` (1,000 development queries, seed 42) | 1,000 | corpus-derived |
| SciFact | BEIR `scifact`; verdicts from the original SciFact claim files | 212 (986 / 211 / 212 split) | domain-specific |

`scripts/make_splits.py` draws splits with seed 42. To use exactly the
queries of the paper, write their ids to `splits/<split>.txt` instead.

For MS MARCO and NQ, in-memory retrieval is too large; pass first-stage
results as TREC run files with `--bm25-run` and `--dense-run`, for example
from a Pyserini BM25 index and a FAISS index of
`msmarco-distilbert-base-v4` embeddings.

## Running the pipeline

`scripts/run_scifact.sh` runs every stage on SciFact. The stages are:

| Stage | Script | Output |
|---|---|---|
| 1. Hybrid retrieval and reranking (N = 50) | `retrieve.py` | `candidates.jsonl` |
| 2. The 13 QPP features and the MRR@10 target | `extract_features.py` | `features.csv` |
| 3. Regressor selection, training and thresholds; RQ1 | `train_controller.py` | `controller.joblib`, `controller_report.json` |
| 4. Co-occurrence graph | `build_kg.py` | `graph.pkl` |
| 5. Baseline RAG, KG-RAG, QPP-KG-RAG, ablations | `run_system.py` | `run_<system>.jsonl` |
| 6. Retrieval, ROUGE-L and faithfulness scores | `evaluate.py` | `eval_<system>.csv` |
| 7. Wilcoxon / McNemar with Holm correction; tertile analysis | `significance.py` | `significance.json` |

Ablations (RQ3) use `run_system.py --system qpp_kg_rag --ablate k|g|lambda`.
Add `--claim-task` for SciFact so that the generator gives a verdict.

### Paper results and the stages that produce them

| Paper | Produced by |
|---|---|
| Table 3, RQ1 predictive validity | `train_controller.py` (`controller_report.json`) |
| Table 4, retrieval and ROUGE-L | `evaluate.py`, `significance.py` |
| Table 5, KG invocation | `evaluate.py` ("KG invoked") |
| Table 6, faithfulness | `evaluate.py`, `significance.py` |
| Table 7, faithfulness by tertile | `significance.py --tertile-system qpp_kg_rag` |
| Table 8, ablation | `run_system.py --ablate ...`, then stages 6–7 |

## Repository structure

```
configs/           settings per dataset (default.yaml holds the paper's values)
src/qpp_rag/
  retrieval.py     hybrid BM25 + dense retrieval, cross-encoder reranking
  features.py      the 13 QPP features
  controller.py    unified controller: regressor, Equation (3), thresholds, decisions
  kg.py            co-occurrence graph, entity matching, expansion, Equation (9)
  generation.py    regime-specific prompts and the generator
  pipeline.py      Algorithm 1 and the three systems
  evaluation/      metrics, faithfulness measures, statistical tests
scripts/           one script per pipeline stage
tests/             unit tests (pytest)
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Citation

```bibtex
@inproceedings{sinha2026qppcontroller,
  title     = {Query Performance Prediction as a Reliability Controller for Adaptive
               Retrieval-Augmented Generation: A Decision-Centric Framework},
  author    = {Sinha, Aparajita and Chakma, Kunal},
  booktitle = {Proceedings of the International Conference on Natural Language Processing (ICON 2026)},
  year      = {2026}
}
```

## Licence

MIT. See `LICENSE`.

## Contact

Aparajita Sinha (aparajitas824@gmail.com), National Institute of Technology Agartala
