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
