# BidMatcher

Hybrid retrieval system for matching Hungarian construction budget line items.
Given the textual description of a budget item, it returns the most similar items
from an existing database of priced line items (Excel).

## How it works

1. **ETL** – Excel budget files are parsed and normalized (description resolving, size patterns, row inheritance).
2. **Lexical retrieval** – BM25 keyword search.
3. **Semantic retrieval** – [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) bi-encoder embeddings.
4. **Fusion** – results of the two retrievers are combined with Reciprocal Rank Fusion (RRF).
5. **Re-ranking** – cross-encoder re-ranking (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`).

## Project structure

```
src/bidmatch/
├── main.py              # entry point
├── config/setting.py    # models, thresholds, paths
├── etl/                 # Excel parsing and preprocessing
├── ml/                  # BM25, hybrid retriever, RRF, matching pipeline
└── eval/                # benchmark / evaluation
models/bid_pricing/      # generated embeddings (not tracked)
```

## Requirements

- Python 3.11 or newer
- ~5 GB free disk space for the downloaded models
- A CUDA GPU is optional; everything runs on CPU, just slower

## Setup

```bash
git clone https://github.com/Factor1g/bidmatcher.git
cd bidmatcher

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

The project itself is installed in editable mode (`-e .` in `requirements.txt`),
so the `bidmatch` package is importable from anywhere inside the venv.

> **GPU (optional):** `pip` installs the CPU build of PyTorch on Windows. For CUDA support,
> install PyTorch first using the command from [pytorch.org](https://pytorch.org/get-started/locally/),
> then run `pip install -r requirements.txt`.

## Usage

```bash
python -m bidmatch.main
```

On the first run:
- the bge-m3 and cross-encoder models are downloaded from Hugging Face automatically,
- the corpus embeddings are generated and saved to `models/bid_pricing/embeddings.npy`.
  This can take a while; later runs reuse the saved file.

Models, `TOP_K`, the hit threshold and file paths can be changed in `src/bidmatch/config/setting.py`.

## Input data

The budget Excel files are not part of the repository. Place them in:

```
<DATA FOLDER – PROJECT_ROOT / "data/raw"> or change is setting.py
```

Output files (`output*.xlsx`, `output*.csv`) are written to the project root and are not tracked.

## Evaluation

```bash
python -m bidmatch.eval.banchmark
```

## Author

Ármai Zsolt – Óbudai Egyetem, Neumann János Informatikai Kar (thesis project)
