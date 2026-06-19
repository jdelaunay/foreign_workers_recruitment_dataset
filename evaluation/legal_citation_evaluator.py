"""
Evaluate legal citation inclusion against the golden standard.

The main metric is gold-coverage: how many gold legal citations are
recovered in the generated response.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.evaluation.permit_evaluator import (
    GLOBAL_MATCH_COMPONENTS,
    compute_component_scores,
)

_ARTICLE_CODE_RE = re.compile(r"[LR]\.?\s?(\d[\d\-]*(?:\s+[A-Z])?)", re.IGNORECASE)
_SERVICE_PUBLIC_RE = re.compile(r"\bF(\d+)\b")
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_ARTICLE_NUMBER_RE = re.compile(r"\barticle\s+(\d+[a-z]*)\b", re.IGNORECASE)
_ARTICLE_BIS_RE = re.compile(r"\b(\d+\s*bis)\b", re.IGNORECASE)

COUNTRY_ALIASES = {
    "algerie": "algeria",
    "algerien": "algeria",
    "algerienne": "algeria",
    "maroc": "morocco",
    "marocain": "morocco",
    "marocaine": "morocco",
    "tunisie": "tunisia",
    "tunisien": "tunisia",
    "tunisienne": "tunisia",
    "mali": "mali",
    "mauritanie": "mauritania",
    "mauritanien": "mauritania",
    "mauritanienne": "mauritania",
    "congo": "congo",
    "suisse": "switzerland",
    "suisse-ue": "switzerland",
    "turquie": "turkey",
    "turc": "turkey",
    "turque": "turkey",
    "france": "france",
    "francais": "france",
    "francaise": "france",
    "ue": "eu",
    "union europeenne": "eu",
    "union européenne": "eu",
}


def _strip_accents(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFD", text)
        if unicodedata.category(char) != "Mn"
    )


def _normalize_free_text(text: str) -> str:
    normalized = _strip_accents(text.lower())
    normalized = re.sub(r"\[.*?\]", " ", normalized)
    normalized = re.sub(r"[«»\"'`|:;,().]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _normalize_code(raw: str) -> str:
    return re.sub(r"([LRD])\.\s*(\d)", lambda m: m.group(1) + m.group(2), raw.upper())


def _extract_bilateral_parties(normalized: str) -> list[str]:
    parties = set()
    if "franco" in normalized:
        parties.add("france")
    for alias, canonical in COUNTRY_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", normalized):
            parties.add(canonical)
    return sorted(parties)


def _extract_bilateral_article(normalized: str) -> str | None:
    article_match = _ARTICLE_NUMBER_RE.search(normalized)
    if article_match:
        return article_match.group(1).replace(" ", "")

    bis_match = _ARTICLE_BIS_RE.search(normalized)
    if bis_match:
        return bis_match.group(1).replace(" ", "")

    return None


def _canonicalize_bilateral_citation(normalized: str) -> str:
    parties = _extract_bilateral_parties(normalized)

    parts = ["BILATERAL"]
    if parties:
        parts.append("parties=" + "-".join(parties))

    if len(parts) == 1:
        parts.append(f"text={normalized}")
    return "|".join(parts)


def canonicalize_citation(citation: str) -> str:
    normalized = _normalize_free_text(citation)

    service_public_match = _SERVICE_PUBLIC_RE.search(citation)
    if service_public_match:
        return f"SERVICE_PUBLIC:F{service_public_match.group(1)}"

    if any(token in normalized for token in ["accord", "convention", "protocole"]):
        parties = _extract_bilateral_parties(normalized)
        if parties:
            return _canonicalize_bilateral_citation(normalized)

    article_match = _ARTICLE_CODE_RE.search(citation)
    if article_match:
        code = _normalize_code(article_match.group())
        if "ceseda" in normalized:
            return f"CESEDA:{code}"
        if "code du travail" in normalized:
            return f"CODE_TRAVAIL:{code}"
        return f"ARTICLE:{code}"

    if (
        "accord" in normalized
        or "convention" in normalized
        or "protocole" in normalized
        or "bilateral" in normalized
        or "bilateral" in citation.lower()
    ):
        return _canonicalize_bilateral_citation(normalized)
    if "decret" in normalized:
        return f"DECRET:{normalized}"

    return f"TEXT:{normalized}"


def citation_family(canonical_citation: str) -> str:
    if canonical_citation.startswith("SERVICE_PUBLIC:"):
        return "service_public"
    if canonical_citation.startswith("CESEDA:"):
        return "ceseda"
    if canonical_citation.startswith("BILATERAL"):
        return "bilateral"
    return "other"


def extract_citations(block: dict[str, Any]) -> list[str]:
    citations = list(block.get("legal_citations", []) or [])
    for step_citations in (block.get("legal_citations_by_step", {}) or {}).values():
        citations.extend(step_citations)
    return [citation for citation in citations if isinstance(citation, str) and citation.strip()]


def deduplicate_preserve_order(values: list[str]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def evaluate_citations(
    entries: list[dict[str, Any]],
    require_full_permit_match: bool = False,
    full_match_components: list[str] | None = None,
) -> dict[str, Any]:
    if full_match_components is None:
        full_match_components = GLOBAL_MATCH_COMPONENTS

    per_profile = []
    macro_recall_values = []
    micro_gold = 0
    micro_found = 0
    skipped = 0
    skipped_empty_gold = 0
    skipped_permit_mismatch = 0
    family_counts: dict[str, dict[str, int]] = {
        "service_public": {"gold": 0, "matched": 0},
        "ceseda": {"gold": 0, "matched": 0},
        "bilateral": {"gold": 0, "matched": 0},
        "other": {"gold": 0, "matched": 0},
    }

    for entry in entries:
        profile = entry.get("profile", {})
        pred_raw = extract_citations(entry.get("response", {}))
        gold_raw = extract_citations(entry.get("golden_standard", {}))

        pred = deduplicate_preserve_order([canonicalize_citation(citation) for citation in pred_raw])
        gold = deduplicate_preserve_order([canonicalize_citation(citation) for citation in gold_raw])

        if not gold:
            skipped += 1
            skipped_empty_gold += 1
            continue

        if require_full_permit_match:
            permit_scores = compute_component_scores(
                entry.get("response", {}).get("general_recommendation"),
                entry.get("golden_standard", {}).get("general_recommendation"),
            )
            permit_match = all(
                permit_scores[component]["match"] for component in full_match_components
            )
            if not permit_match:
                skipped += 1
                skipped_permit_mismatch += 1
                continue

        pred_set = set(pred)
        gold_set = set(gold)
        matched = [citation for citation in gold if citation in pred_set]
        missing = [citation for citation in gold if citation not in pred_set]

        family_breakdown = {
            "service_public": {"n_gold": 0, "n_matched": 0, "recall": None},
            "ceseda": {"n_gold": 0, "n_matched": 0, "recall": None},
            "bilateral": {"n_gold": 0, "n_matched": 0, "recall": None},
            "other": {"n_gold": 0, "n_matched": 0, "recall": None},
        }

        for citation in gold:
            family = citation_family(citation)
            family_breakdown[family]["n_gold"] += 1
            family_counts[family]["gold"] += 1

        for citation in matched:
            family = citation_family(citation)
            family_breakdown[family]["n_matched"] += 1
            family_counts[family]["matched"] += 1

        for stats in family_breakdown.values():
            if stats["n_gold"]:
                stats["recall"] = stats["n_matched"] / stats["n_gold"]

        recall = len(matched) / len(gold) if gold else 0.0
        macro_recall_values.append(recall)
        micro_gold += len(gold)
        micro_found += len(matched)

        per_profile.append(
            {
                "filename": profile.get("filename"),
                "nationality": profile.get("nationality"),
                "n_pred": len(pred),
                "n_gold": len(gold),
                "n_matched_gold": len(matched),
                "gold_coverage_recall": recall,
                "pred_citations_raw": pred_raw,
                "gold_citations_raw": gold_raw,
                "matched_gold_citations": matched,
                "missing_gold_citations": missing,
                "family_breakdown": family_breakdown,
            }
        )

    n_evaluated = len(per_profile)
    family_breakdown_aggregated = {}
    for family, counts in family_counts.items():
        gold_count = counts["gold"]
        matched_count = counts["matched"]
        family_breakdown_aggregated[family] = {
            "n_gold": gold_count,
            "n_matched": matched_count,
            "gold_coverage_recall": matched_count / gold_count if gold_count else 0.0,
        }

    aggregated = {
        "macro_gold_coverage_recall": (
            sum(macro_recall_values) / n_evaluated if n_evaluated else 0.0
        ),
        "micro_gold_coverage_recall": (micro_found / micro_gold if micro_gold else 0.0),
        "n_evaluated": n_evaluated,
        "n_skipped": skipped,
        "n_skipped_empty_gold": skipped_empty_gold,
        "n_skipped_permit_mismatch": skipped_permit_mismatch,
        "n_gold_citations_total": micro_gold,
        "n_gold_citations_matched": micro_found,
        "require_full_permit_match": require_full_permit_match,
        "full_match_components": full_match_components,
        "family_breakdown": family_breakdown_aggregated,
    }

    return {
        "aggregated": aggregated,
        "per_profile": per_profile,
    }


def report(results: dict[str, Any]) -> None:
    aggregated = results["aggregated"]
    print("=" * 65)
    print("LEGAL CITATION INCLUSION")
    print("=" * 65)
    print(f"Profils evalues : {aggregated['n_evaluated']}")
    print(f"Profils ignores : {aggregated['n_skipped']}")
    print(f"Profils ignores (gold vide) : {aggregated['n_skipped_empty_gold']}")
    print(
        "Profils ignores (titre incompatible) : "
        f"{aggregated['n_skipped_permit_mismatch']}"
    )
    print(f"Citations gold totales : {aggregated['n_gold_citations_total']}")
    print(f"Citations gold retrouvees : {aggregated['n_gold_citations_matched']}")
    print()
    print(
        f"Macro gold coverage recall : {aggregated['macro_gold_coverage_recall']:.3f}"
    )
    print(
        f"Micro gold coverage recall : {aggregated['micro_gold_coverage_recall']:.3f}"
    )
    print()
    print("Par famille :")
    for family in ["service_public", "ceseda", "bilateral", "other"]:
        stats = aggregated["family_breakdown"][family]
        print(
            f"  - {family}: recall={stats['gold_coverage_recall']:.3f} "
            f"({stats['n_matched']}/{stats['n_gold']})"
        )


def load_entries(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise TypeError("Input JSON must contain a list of records.")
    return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate inclusion of gold legal citations in generated responses."
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        default="data/rag_qwen35_27b_final_output_annotated_profiles.json",
        help="Annotated JSON containing response and golden_standard.",
    )
    parser.add_argument(
        "--output",
        help="Optional path to save the evaluation results as JSON.",
    )
    parser.add_argument(
        "--require-full-permit-match",
        action="store_true",
        help=(
            "Evaluate legal citations only when the predicted permit matches the gold "
            "permit under the selected components."
        ),
    )
    parser.add_argument(
        "--full-match-components",
        nargs="+",
        choices=GLOBAL_MATCH_COMPONENTS,
        default=GLOBAL_MATCH_COMPONENTS,
        help=(
            "Permit sub-metrics that must all match when "
            "--require-full-permit-match is enabled."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    entries = load_entries(args.input_path)
    results = evaluate_citations(
        entries,
        require_full_permit_match=args.require_full_permit_match,
        full_match_components=args.full_match_components,
    )
    report(results)

    if args.output:
        output_path = Path(args.output)
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=4)
            handle.write("\n")
        print(f"Results written to {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
