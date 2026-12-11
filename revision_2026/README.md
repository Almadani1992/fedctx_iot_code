# FedCTX-IoT — corrected pipeline and results (2026 revision)

This folder holds the code and the per-run results behind the revised manuscript
"FedCTX-IoT: A Personalised Federated CNN-Transformer Framework with Differentially Private
Training and Two-Tier Explainability for IoT Intrusion Detection".

It replaces the earlier sliding-window pipeline in the repository root, which let test windows
overlap training windows. The revised pipeline classifies single flows after de-duplication and
splits at the flow level.

## Contents

| Path | What it is |
|---|---|
| `code/prep_data.py` | Builds de-duplicated, per-flow `.npz` files for CICIoT2023, Edge-IIoTset and N-BaIoT |
| `code/fedctx_exp.py` | Experiment runner: FedCTX-IoT (shared CNN backbone with DP-SGD, local Transformer encoder and head, top-k with error feedback after the DP noise) and all baselines |
| `code/tune.py`, `code/run_experiments.bat` | Hyper-parameter check and the batch file used to run the grid |
| `analysis/analyze.py`, `analysis/gen_results.py` | Statistics (exact Wilcoxon with Holm correction, Nadeau-Bengio corrected t-test, bootstrap CIs, Cohen's d_z) and every table and figure of the paper |
| `results/*.jsonl` | One JSON line per run (dataset, method, seed, metrics, epsilon, bytes, timing); `combined.jsonl` is the merged file used by the analysis |

## Reproducing

```
pip install torch numpy pandas scipy scikit-learn opacus matplotlib
FEDCTX_RAW=/path/to/raw FEDCTX_DATA=data python code/prep_data.py   # raw folder holds ciciot2023_clean.parquet, edge_ml.csv, nbaiot/*.tar.gz
python code/fedctx_exp.py --help               # runs one configuration; results are appended as JSON lines
python analysis/analyze.py results/combined.jsonl analysis_out   # statistics, tables, figures, summary.json
python analysis/gen_results.py analysis_out/summary.json results_section.tex
```

The datasets are public (CICIoT2023, Edge-IIoTset, N-BaIoT) and are not redistributed here.
