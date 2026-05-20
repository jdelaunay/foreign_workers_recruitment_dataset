"""
Add cosine similarity scores between the justification text and its cited legal articles.

For each profile in output_all_profiles.json, the script:
  1. Encodes the justification text with BAAI/bge-m3 (same model used to build the index).
  2. Retrieves the stored embedding of each cited article from ChromaDB.
  3. Computes cosine similarity and adds the results under cosine_similarity_justification.

Usage:
    conda run -n foreign_workers_dataset python cosine_similarity.py \
        results/output_all_profiles.json results/output_all_profiles_with_similarity.json
"""

import json
import re
import sys
import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer

from checking.citations import (
    _infer_collection,
    _normalize_code,
    _ARTICLE_CODE_RE,
    _SERVICE_PUBLIC_RE,
    verify_citations,
    annotate_citations,
)

_ANNOTATION_RE = re.compile(r"\s*\[.*?\]\s*$")


def _strip_annotation(citation: str) -> str:
    """Remove trailing markers added by annotate_citations (e.g. '[✓ trouvé …]')."""
    return _ANNOTATION_RE.sub("", citation).strip()


def _strip_response_annotations(response: dict) -> None:
    """Strip annotation markers from legal_citations fields in-place."""
    response["legal_citations"] = [
        _strip_annotation(c) for c in response.get("legal_citations", [])
    ]
    response["legal_citations_by_step"] = {
        step: [_strip_annotation(c) for c in citations]
        for step, citations in response.get("legal_citations_by_step", {}).items()
    }


def _get_article_embedding(citation: str, chroma_collections: dict) -> list | None:
    citation = _strip_annotation(citation)
    collection_name = _infer_collection(citation)

    if collection_name in ("ceseda", "code_du_travail"):
        raw_match = re.search(r"[LRlr]\.?\d[\d\-]*(?:\s+[A-Za-z])?", citation)
        if not raw_match:
            return None
        normalized_code = _normalize_code(raw_match.group())
        col = chroma_collections[collection_name]
        rows = col.get(
            where={"code": normalized_code}, limit=1, include=["embeddings"]
        )
        if rows["ids"]:
            return rows["embeddings"][0]

    elif collection_name == "service_public":
        sp_match = _SERVICE_PUBLIC_RE.search(citation)
        if not sp_match:
            return None
        fid = sp_match.group(1)
        col = chroma_collections["service_public"]
        rows = col.get(
            where={"doc_id": {"$eq": f"F{fid}"}}, limit=1, include=["embeddings"]
        )
        if rows["ids"]:
            return rows["embeddings"][0]

    return None


def _cosine_similarity(a, b) -> float:
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def add_cosine_similarities(
    data: list[dict],
    chroma_collections: dict,
    embed_model: SentenceTransformer,
) -> list[dict]:
    for item in data:
        response = item.get("response")
        if not isinstance(response, dict):
            continue

        _strip_response_annotations(response)
        justification = response.get("justification", "")
        legal_citations = response.get("legal_citations", [])

        if not justification or not legal_citations:
            response["cosine_similarity_justification"] = {}
            continue

        justification_emb = embed_model.encode(justification, show_progress_bar=False)

        sims: dict[str, float | None] = {}
        for citation in legal_citations:
            article_emb = _get_article_embedding(citation, chroma_collections)
            if article_emb is not None:
                sims[citation] = round(_cosine_similarity(justification_emb, article_emb), 4)
            else:
                sims[citation] = None
        response["cosine_similarity_justification"] = sims

        citation_check = verify_citations(response, None, chroma_collections)
        missing = [c for c, v in citation_check.items() if v["found"] is False]
        if missing:
            print(f"WARNING: {len(missing)} citation(s) not found in database: {missing}")
        annotate_citations(response, citation_check)

    return data


def main():
    input_path = sys.argv[1] if len(sys.argv) > 1 else "results/output_all_profiles.json"
    output_path = (
        sys.argv[2] if len(sys.argv) > 2 else "results/output_all_profiles_with_similarity.json"
    )

    print(f"Loading {input_path}...")
    with open(input_path, encoding="utf-8") as f:
        data = json.load(f)

    print("Connecting to ChromaDB...")
    client = chromadb.PersistentClient(path="./chroma_db")
    chroma_collections = {
        "ceseda": client.get_collection("ceseda"),
        "code_du_travail": client.get_collection("code_du_travail"),
        "bilateral": client.get_collection("bilateral"),
        "service_public": client.get_collection("service_public"),
    }

    print("Loading embedding model BAAI/bge-m3...")
    embed_model = SentenceTransformer("BAAI/bge-m3")

    print(f"Computing similarities for {len(data)} result(s)...")
    data = add_cosine_similarities(data, chroma_collections, embed_model)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

    print(f"Saved to {output_path}")

    # Print a summary of scores for a quick sanity check
    for i, item in enumerate(data):
        response = item.get("response", {})
        print(f"\n--- Result {i + 1} ---")
        sims = response.get("cosine_similarity_justification", {})
        if sims:
            print("  justification vs legal_citations:")
            for citation, score in sims.items():
                print(f"    {citation}: {score}")


if __name__ == "__main__":
    main()
