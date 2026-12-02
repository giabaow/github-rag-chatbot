# Retrieval evaluation

Does the chatbot's retriever return a chunk from the right file? This checks retrieval only, so it needs no LLM and no API key.

- `questions.json`: 22 code questions about [psf/requests](https://github.com/psf/requests), each with the file(s) that answer it. Expected files were checked by hand against the source, and the questions avoid file names.
- `retrieval_eval.py`: indexes the repository with the chatbot's own loader, chunker and ChromaDB store, then reports **hit@k** (a chunk from an expected file is in the top k) and **MRR**. Ranks are over chunks, as the chatbot sees them.
- `metrics.py` and `test_metrics.py`: the metric functions and their tests.

```bash
python -m eval.retrieval_eval                     # real pipeline: MiniLM embeddings + ChromaDB
python -m eval.retrieval_eval --retriever tfidf   # lexical baseline (pip install scikit-learn)
pytest eval/test_metrics.py
```

Results are written to `eval/results_<retriever>.json`.

## Results

TF-IDF baseline over the same 617 chunks (22 questions):

| Retriever | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|
| TF-IDF baseline | 0.50 | 0.68 | 0.86 | 0.91 | 0.63 |
| MiniLM + ChromaDB (the chatbot) | 0.77 | 0.91 | 0.95 | 0.95 | 0.84 |

MiniLM misses two questions in the top 3: the package-version question (`__version__.py` is too short to embed well) and the bug-report-info question (documentation text outranks `help.py`). Hybrid keyword and embedding search is the obvious next step.

## Limits

One repository, 22 questions, file-level relevance (a chunk from the right file counts even if it is not the best passage). This is a smoke test for retrieval quality, not a benchmark.
