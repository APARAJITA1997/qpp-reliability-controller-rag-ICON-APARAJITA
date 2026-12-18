#!/usr/bin/env bash
# Full pipeline on SciFact, the smallest dataset. Requires a GPU for generation.
set -euo pipefail
D=data/scifact
O=outputs/scifact
CFG=configs/scifact.yaml
mkdir -p $O

python scripts/make_splits.py --data-dir $D --source all --names train val test --sizes 986 211 212
python scripts/retrieve.py         --config $CFG --data-dir $D --out $O/candidates.jsonl
python scripts/extract_features.py --config $CFG --data-dir $D --candidates $O/candidates.jsonl --out $O/features.csv
python scripts/train_controller.py --config $CFG --features $O/features.csv --out-dir $O
python scripts/build_kg.py         --config $CFG --data-dir $D --out $O/graph.pkl

COMMON="--config $CFG --data-dir $D --candidates $O/candidates.jsonl --claim-task"
QPP="--graph $O/graph.pkl --features $O/features.csv --controller $O/controller.joblib"
python scripts/run_system.py $COMMON --system baseline   --out $O/run_baseline.jsonl
python scripts/run_system.py $COMMON --system kg_rag     --graph $O/graph.pkl --out $O/run_kg_rag.jsonl
python scripts/run_system.py $COMMON --system qpp_kg_rag $QPP --out $O/run_qpp_kg_rag.jsonl

for S in baseline kg_rag qpp_kg_rag; do
  python scripts/evaluate.py --config $CFG --data-dir $D --run $O/run_$S.jsonl --out $O/eval_$S.csv
done

python scripts/significance.py \
  --systems baseline=$O/eval_baseline.csv kg_rag=$O/eval_kg_rag.csv qpp_kg_rag=$O/eval_qpp_kg_rag.csv \
  --tertile-system qpp_kg_rag --out $O/significance.json
