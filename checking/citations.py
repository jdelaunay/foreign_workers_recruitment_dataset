import json
import re


_ARTICLE_CODE_RE = re.compile(r"[LRD]\.?\s?(\d[\d\-]*(?:\s+[A-Z])?)", re.IGNORECASE)
_SERVICE_PUBLIC_RE = re.compile(r"\bF(\d+)\b")

def _get_chroma_collections(_chroma_client=None) -> dict[str, object]:
    return {
        "ceseda": _chroma_client.get_collection("ceseda"),
        "code_du_travail": _chroma_client.get_collection("code_du_travail"),
        "bilateral": _chroma_client.get_collection("bilateral"),
        "service_public": _chroma_client.get_collection("service_public"),
    }

def _infer_collection(citation: str) -> str | None:
    lower = citation.lower()
    if "ceseda" in lower:
        return "ceseda"
    if "service-public" in lower or "service public" in lower:
        return "service_public"
    if "code du travail" in lower:
        return "code_du_travail"
    if "accord" in lower or "bilatéral" in lower or "bilatérale" in lower or "décret" in lower:
        return "bilateral"
    return None


def _normalize_code(raw: str) -> str:
    """Remove dot after L/R prefix: L.421-11 → L421-11"""
    return re.sub(r"([LRDlrd])\.\s*(\d)", lambda m: m.group(1).upper() + m.group(2), raw)


def verify_citations(response_json: dict, _chroma_client, chroma_collections: dict | None = None) -> dict:
    """Check whether each cited legal article exists in the ChromaDB database.

    Returns a dict mapping each citation string to:
      {"found": bool, "collection": str | None, "code": str | None}
    """
    if chroma_collections is None:
        chroma_collections = _get_chroma_collections(_chroma_client)

    all_citations: list[str] = list(response_json.get("legal_citations", []))
    for step_citations in response_json.get("legal_citations_by_step", {}).values():
        all_citations.extend(step_citations)
    all_citations = list(dict.fromkeys(all_citations))  # deduplicate, preserve order

    results = {}
    for citation in all_citations:
        collection_name = _infer_collection(citation)
        normalized_code = None
        found = False

        if collection_name in ("ceseda", "code_du_travail"):
            match = _ARTICLE_CODE_RE.search(citation)
            if match:
                raw_code = match.group()
                normalized_code = _normalize_code(raw_code)
                col = chroma_collections[collection_name]
                rows = col.get(where={"code": normalized_code}, limit=1)
                found = len(rows["ids"]) > 0

        elif collection_name == "service_public":
            sp_match = _SERVICE_PUBLIC_RE.search(citation)
            if sp_match:
                fid = sp_match.group(1)
                normalized_code = f"F{fid}"
                col = chroma_collections["service_public"]
                rows = col.get(where={"doc_id": {"$eq": f"F{fid}"}}, limit=1)
                found = len(rows["ids"]) > 0

        elif collection_name == "bilateral":
            # Bilateral entries are not keyed by a short code; flag as unverifiable
            normalized_code = None
            found = None  # type: ignore[assignment]

        results[citation] = {
            "found": found,
            "collection": collection_name,
            "code": normalized_code,
        }

    return results

def annotate_citations(response_json: dict, citation_check: dict) -> dict:
    """Append a status marker to each citation based on its presence in ChromaDB."""
    missing = {c for c, v in citation_check.items() if v["found"] is False}
    found = {c for c, v in citation_check.items() if v["found"] is True}

    def _mark(citation: str) -> str:
        if citation in missing:
            return citation + " [⚠ non trouvé dans la base]"
        if citation in found:
            return citation + " [✓ trouvé dans la base]"
        return citation

    response_json["legal_citations"] = [_mark(c) for c in response_json.get("legal_citations", [])]
    response_json["legal_citations_by_step"] = {
        step: [_mark(c) for c in citations]
        for step, citations in response_json.get("legal_citations_by_step", {}).items()
    }
    return response_json
