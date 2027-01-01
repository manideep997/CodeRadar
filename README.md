# CodeRadar

Neural code search and retrieval using deep learning.

A CPU-friendly research project for searching real Python functions by natural-language intent. The experiment compares lexical retrieval with a trained dual encoder using identical held-out candidates.

## Stage 1 — real dataset

Install Python 3.10–3.13 and create a virtual environment:

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
```

The dataset builder extracts documented functions from the installed Python standard library, removes the docstring from the code, deduplicates exact functions and query text, and assigns entire top-level packages to train, validation or test. It requires no external download and produces actual code/docstring pairs, not synthetic data. Raw source and generated model artifacts stay out of Git.

The Python standard library is distributed under the PSF license. The generated corpus is not committed; users regenerate it from their own installation. Corpus size and results depend on the Python version.

## Stage 2 — lexical baseline and measurement

Tokenize natural language and identifiers into words, including camelCase and snake_case. A TF-IDF baseline uses unigrams and bigrams with cosine similarity. Its vocabulary is fitted on training pairs only.

On held-out queries, rank the documented function among all functions in the same held-out split. Report MRR (mean reciprocal rank), Recall@1/5/10, and median rank. This is single-positive retrieval, not classification accuracy; other relevant functions may exist but are not labeled.

## Stage 3 — neural dual encoder

The two towers use sparse hashed identifier and word features, trainable dense layers, tanh activation and normalized embedding vectors. A symmetric in-batch contrastive loss increases similarity for matched query/code pairs and decreases similarity for other batch pairs. The implementation includes explicit backpropagation and Adam in NumPy, avoiding GPU and heavy framework installs.

The lexical and neural scores can be combined after per-query standardization. The checkpoint and hybrid weight are chosen using validation MRR only. The test split is evaluated after selection.

## Stage 4 — run the full pipeline and web interface

```sh
python -m coderadar.cli prepare
python -m coderadar.cli train --epochs 12
python -m coderadar.cli serve
```

Open http://127.0.0.1:8000 for the search interface or http://127.0.0.1:8000/docs for OpenAPI. Search covers the full local corpus for exploration; the benchmark evaluates only held-out candidates.

Use the API: `GET /api/search?q=parse%20a%20url&mode=hybrid&k=5`, `GET /api/metrics`, and `GET /api/health`. Code is displayed as text, never executed. Model checkpoints use NumPy arrays (no pickle).

## Stage 5 — tests and CI

```sh
python -m pip install -e ".[test]"
python -m unittest discover -s tests -v
```

Tests cover docstring removal, package grouping, tokenization, ranking metrics, normalization, a finite-difference gradient check, neural training/checkpoint round-trip, ranking, and API behavior. The real-corpus API integration test runs after preparation and training. GitHub Actions runs tests and a two-epoch CPU training smoke test on Python 3.11 and 3.12.

## Optional cloud workflow

GitHub Actions (Microsoft-owned) is the default CI service; the experiment runs locally without cloud fees. To store artifacts in AWS, use an existing authorized S3 bucket with the AWS CLI and appropriate IAM policies, for example `aws s3 cp artifacts/model.npz s3://YOUR_BUCKET/coderadar/model.npz`. AWS storage and transfer can incur charges. No cloud resources are provisioned or required, and no credentials belong in the repository.

## Stage 6 — measured benchmark

Reference run: CPython 3.12, seed 42, 12 epochs, batch size 64, 4,096 hashed input features, 128 hidden units and 64-dimensional embeddings. The validation-selected checkpoint is epoch 5; neural weight is 0.50.

| Dataset | Count |
|---|---:|
| Train | 2,717 |
| Validation | 437 |
| Test | 251 |
| Total | 3,405 |

| Method | MRR | Recall@1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|
| TF-IDF | 0.360 | 22.3% | 52.2% | 62.9% |
| Neural | 0.156 | 8.4% | 19.5% | 31.1% |
| Hybrid | **0.381** | **24.3%** | **53.8%** | **66.9%** |

The hybrid gains 2.1 MRR percentage points over TF-IDF; the neural model alone is substantially weaker. The low validation MRR and rapidly falling training loss indicate overfitting. There is no claim of state-of-the-art performance. The evaluation uses one documented function per query, which may miss other correct results. Training and evaluation took 6.71 seconds on the execution environment (not the user's laptop); timing varies by hardware.

See [raw measured metrics](docs/benchmark.json) and the [dataset manifest](docs/dataset-manifest.json). These are reference records, not a claim that every Python installation reproduces the same corpus or exact measurements.

## Stage 7 — architecture and next steps

```mermaid
flowchart LR
  A[Local Python source] --> B[AST extraction and split]
  B --> C[Train-only TF-IDF]
  B --> D[Train dual encoder]
  C --> E[Validation weight selection]
  D --> E
  E --> F[Held-out benchmark]
  C --> G[Search index]
  D --> G
  G --> H[FastAPI]
  H --> I[Browser dashboard]
```

- `coderadar/data.py`: AST extraction, group split and manifest
- `coderadar/retrieval.py`: lexical scoring, hashing and ranking metrics
- `coderadar/neural.py`: forward pass, contrastive gradient, Adam and checkpoint
- `coderadar/experiment.py`: training, validation, test evaluation
- `coderadar/search.py`: cached corpus index and three retrieval methods
- `coderadar/api.py`: health, metrics, search and static UI
- `coderadar/cli.py`: repeatable prepare/train/serve commands
- `tests/`: regression and API tests
- `.github/workflows/ci.yml`: CPU smoke-test pipeline

Next research priorities: evaluate on a larger licensed code-search benchmark such as CodeSearchNet, add repository-held splits and near-duplicate detection, compare BM25 and pretrained code encoders, and measure significance and latency. This prototype is a small, reproducible first experiment, not a production-scale semantic search engine.
