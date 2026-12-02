"""Small retrieval evaluation for the GitHub RAG Chatbot.

Question: for a code question, does the chatbot's retriever put a chunk from the
right file in its top-k results? This measures retrieval only (no LLM call, no API key).

Run from the repository root:
    python -m eval.retrieval_eval                     # the real pipeline (MiniLM + ChromaDB)
    python -m eval.retrieval_eval --retriever tfidf   # lexical baseline (needs scikit-learn)

Metrics: hit@k (a chunk from an expected file is in the top k) and MRR (mean
reciprocal rank of the first such chunk). Ranks are over chunks, as the chatbot sees them.
"""
import argparse
import json
import sys
from pathlib import Path

from backend.rag.chunker import chunk_files
from backend.rag.repo_loader import clone_repo, extract_files, repo_name_from_url
from eval.metrics import first_relevant_rank, summarise

HERE = Path(__file__).parent


def build_pipeline_retriever(chunks, collection):
    """The chatbot's own retriever: MiniLM embeddings in ChromaDB (backend.rag.vector_store)."""
    from backend.rag.vector_store import build_vector_store, similarity_search

    store = build_vector_store(chunks, collection)
    return lambda q, k: [d.metadata["file_path"] for d, _ in similarity_search(q, store, top_k=k)]


def build_tfidf_retriever(chunks):
    """Lexical baseline: TF-IDF over the same chunks, cosine similarity."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel

    vec = TfidfVectorizer(token_pattern=r"[A-Za-z_]{2,}", lowercase=True, sublinear_tf=True)
    matrix = vec.fit_transform([c["text"] for c in chunks])
    paths = [c["metadata"]["file_path"] for c in chunks]

    def retrieve(q, k):
        scores = linear_kernel(vec.transform([q]), matrix).ravel()
        return [paths[i] for i in scores.argsort()[::-1][:k]]

    return retrieve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(HERE / "questions.json"))
    ap.add_argument("--repo-path", help="use an existing local clone instead of cloning")
    ap.add_argument("--retriever", choices=["pipeline", "tfidf"], default="pipeline")
    ap.add_argument("--ks", default="1,3,5,10")
    ap.add_argument("--out", help="default: eval/results_<retriever>.json")
    args = ap.parse_args()

    spec = json.loads(Path(args.questions).read_text())
    ks = [int(k) for k in args.ks.split(",")]

    repo_path = Path(args.repo_path) if args.repo_path else clone_repo(spec["repo"], Path("data/eval_repo"))
    chunks = chunk_files(extract_files(repo_path))

    if args.retriever == "pipeline":
        retrieve = build_pipeline_retriever(chunks, "eval-" + repo_name_from_url(spec["repo"]))
    else:
        retrieve = build_tfidf_retriever(chunks)

    ranks, rows = [], []
    for item in spec["questions"]:
        retrieved = retrieve(item["question"], max(ks))
        rank = first_relevant_rank(retrieved, item["expected_files"])
        ranks.append(rank)
        rows.append({"question": item["question"], "expected": item["expected_files"],
                     "rank": rank, "top3": retrieved[:3]})

    result = summarise(ranks, ks)
    result.update({"retriever": args.retriever, "repo": spec["repo"], "chunks": len(chunks)})
    out = Path(args.out) if args.out else HERE / f"results_{args.retriever}.json"
    out.write_text(json.dumps({"summary": result, "details": rows}, indent=2))

    print(f"\nRetriever: {args.retriever} | repo: {spec['repo']} | {len(chunks)} chunks | {result['questions']} questions")
    for k in ks:
        print(f"  hit@{k:<2} {result[f'hit@{k}']:.2f}")
    print(f"  MRR    {result['mrr']:.2f}")
    misses = [r for r in rows if r["rank"] is None or r["rank"] > ks[1]]
    if misses:
        print(f"\nQuestions where the right file is not in the top {ks[1]}:")
        for r in misses:
            print(f"  - {r['question']}\n    expected {r['expected']}, rank {r['rank']}, got {r['top3']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
