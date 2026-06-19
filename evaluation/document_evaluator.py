"""
Evaluate required documents in `response` against `golden_standard`.

Matching is done with soft semantic similarity using BAAI/bge-m3 embeddings
and a greedy one-to-one assignment.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.evaluation.permit_evaluator import (
    GLOBAL_MATCH_COMPONENTS,
    compute_component_scores,
)


DEFAULT_THRESHOLD = 0.80
DEFAULT_MODEL_NAME = "BAAI/bge-m3"
CANONICAL_RULES = [
    (
        [
            "e-photo",
            "e photo",
            "ephoto",
            "photo d identite",
            "photos d identite",
            "photographie d identite",
            "photographies d identite",
            "3 photos",
            "3 photographies",
            "photos d identite recentes",
            "photographies d identite recentes",
            "photo recente",
        ],
        "PHOTO_IDENTITE",
    ),
    (["justificatif de domicile"], "JUSTIF_DOMICILE"),
    (
        [
            "engagement a respecter les principes de la republique",
            "contrat d engagement au respect des principes",
        ],
        "ENGAGEMENT_REPUBLIQUE",
    ),
    (
        ["certificat medical", "certificat de controle medical"],
        "CERT_MEDICAL_OFII",
    ),
    (
        [
            "passeport valide",
            "passeport en cours de validite",
            "passeport",
        ],
        "PASSEPORT",
    ),
    (
        [
            "titre de sejour en cours de validite",
            "carte de sejour actuelle",
            "titre de sejour actuel",
            "certificat de residence actuel",
            "vls-ts",
            "visa de long sejour valant titre de sejour",
        ],
        "TITRE_SEJOUR_ACTUEL",
    ),
    (["autorisation de travail"], "AUTORISATION_TRAVAIL"),
    (
        [
            "extrait d acte de naissance",
            "copie integrale d acte de naissance",
            "acte de naissance avec filiation",
            "acte de naissance",
        ],
        "ACTE_NAISSANCE",
    ),
    (
        [
            "acte de mariage",
            "copie integrale de l acte de mariage",
            "copie integrale d acte de mariage",
            "copie de l acte de mariage",
            "livret de famille",
            "mariage transcrit",
            "transcription de mariage",
        ],
        "ACTE_MARIAGE",
    ),
    (["copie des diplomes", "diplome", "releve de notes"], "DIPLOME"),
    (["cv", "curriculum vitae"], "CV"),
    (
        [
            "contrat de travail",
            "promesse d embauche",
            "attestation employeur",
            "attestation d emploi",
        ],
        "CONTRAT_TRAVAIL",
    ),
]


@dataclass
class DocumentMatch:
    pred_doc: str
    gold_doc: str
    similarity: float
    is_match: bool


@dataclass
class DocumentScores:
    precision: float
    recall: float
    f1: float
    n_pred: int
    n_gold: int
    n_matches: int
    matches: list[DocumentMatch] = field(default_factory=list)
    unmatched_pred: list[str] = field(default_factory=list)
    unmatched_gold: list[str] = field(default_factory=list)


def _strip_accents(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFD", text)
        if unicodedata.category(char) != "Mn"
    )


def normalize_doc(text: str) -> str:
    if not text:
        return ""

    normalized = text.lower()
    normalized = _strip_accents(normalized)
    normalized = re.sub(
        r"\((?:ceseda|code du travail|article|decret|arrete|loi|ordonnance)[^)]*\)",
        "",
        normalized,
    )
    normalized = re.sub(r"[-_/]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def extract_euro_amounts(text: str) -> set[float]:
    if not text:
        return set()

    normalized = normalize_doc(text)
    amounts: set[float] = set()

    for match in re.finditer(
        r"(\d+(?:[.,]\d+)?)\s*(?:€|euros?|euro)(?=\W|$)",
        normalized,
    ):
        raw_amount = match.group(1).replace(",", ".")
        try:
            amounts.add(float(raw_amount))
        except ValueError:
            continue

    return amounts


def extract_month_durations(text: str) -> set[int]:
    if not text:
        return set()

    normalized = normalize_doc(text)
    durations: set[int] = set()

    for match in re.finditer(r"(\d+)\s*mois\b", normalized):
        try:
            durations.add(int(match.group(1)))
        except ValueError:
            continue

    return durations


def euro_amounts_compatible(pred_doc: str, gold_doc: str) -> bool:
    pred_amounts = extract_euro_amounts(pred_doc)
    gold_amounts = extract_euro_amounts(gold_doc)

    if pred_amounts and gold_amounts:
        return pred_amounts == gold_amounts
    return True


def domicile_durations_compatible(pred_doc: str, gold_doc: str) -> bool:
    if get_canonical_label(pred_doc) != "JUSTIF_DOMICILE":
        return True
    if get_canonical_label(gold_doc) != "JUSTIF_DOMICILE":
        return True

    pred_durations = extract_month_durations(pred_doc)
    gold_durations = extract_month_durations(gold_doc)

    if pred_durations and gold_durations:
        return pred_durations == gold_durations
    return True


def documents_compatible(pred_doc: str, gold_doc: str) -> bool:
    return euro_amounts_compatible(pred_doc, gold_doc) and domicile_durations_compatible(
        pred_doc,
        gold_doc,
    )


def deduplicate_docs(docs: list[str]) -> list[str]:
    seen = set()
    result = []

    for doc in docs:
        key = normalize_doc(doc)
        if key and key not in seen:
            seen.add(key)
            result.append(doc)

    return result


def extract_documents(response: dict[str, Any]) -> list[str]:
    required = response.get("required_documents", []) or []
    if required:
        return deduplicate_docs(
            [doc for doc in required if isinstance(doc, str) and doc.strip()]
        )

    docs_by_step = response.get("documents_by_step", {}) or {}
    if docs_by_step:
        all_docs: list[str] = []
        for step_docs in docs_by_step.values():
            if isinstance(step_docs, list):
                all_docs.extend(
                    doc for doc in step_docs if isinstance(doc, str) and doc.strip()
                )
            elif isinstance(step_docs, str) and step_docs.strip():
                all_docs.append(step_docs)
        return deduplicate_docs(all_docs)

    return []


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0

    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _to_float_list(vector: Any) -> list[float]:
    if hasattr(vector, "tolist"):
        return vector.tolist()
    return [float(value) for value in vector]


def encode_documents(
    texts: list[str],
    embedding_model: Any,
) -> list[list[float]]:
    if not texts:
        return []

    normalized = [normalize_doc(text) for text in texts]

    if hasattr(embedding_model, "get_text_embedding_batch"):
        vectors = embedding_model.get_text_embedding_batch(normalized)
        return [_to_float_list(vector) for vector in vectors]

    if hasattr(embedding_model, "encode"):
        vectors = embedding_model.encode(normalized, batch_size=64, show_progress_bar=False)
        return [_to_float_list(vector) for vector in vectors]

    if hasattr(embedding_model, "embed_documents"):
        vectors = embedding_model.embed_documents(normalized)
        return [_to_float_list(vector) for vector in vectors]

    if hasattr(embedding_model, "get_text_embedding"):
        return [
            _to_float_list(embedding_model.get_text_embedding(text))
            for text in normalized
        ]

    raise ValueError(
        f"Unsupported embedding interface: {type(embedding_model).__name__}"
    )


def get_canonical_label(text: str) -> str | None:
    normalized = normalize_doc(text)
    for patterns, label in CANONICAL_RULES:
        if any(pattern in normalized for pattern in patterns):
            return label
    return None


def rule_based_match(
    pred_docs: list[str],
    gold_docs: list[str],
) -> tuple[list[DocumentMatch], list[str], list[str]]:
    pred_buckets: dict[str, list[str]] = {}
    gold_buckets: dict[str, list[str]] = {}
    unmatched_pred: list[str] = []
    unmatched_gold: list[str] = []

    for doc in pred_docs:
        label = get_canonical_label(doc)
        if label is None:
            unmatched_pred.append(doc)
            continue
        pred_buckets.setdefault(label, []).append(doc)

    for doc in gold_docs:
        label = get_canonical_label(doc)
        if label is None:
            unmatched_gold.append(doc)
            continue
        gold_buckets.setdefault(label, []).append(doc)

    matches: list[DocumentMatch] = []
    all_labels = set(pred_buckets) | set(gold_buckets)
    for label in all_labels:
        pred_items = pred_buckets.get(label, [])
        gold_items = gold_buckets.get(label, [])
        used_gold: set[int] = set()

        for pred_doc in pred_items:
            matched = False
            for gold_index, gold_doc in enumerate(gold_items):
                if gold_index in used_gold:
                    continue
                if not documents_compatible(pred_doc, gold_doc):
                    continue

                used_gold.add(gold_index)
                matches.append(
                    DocumentMatch(
                        pred_doc=pred_doc,
                        gold_doc=gold_doc,
                        similarity=1.0,
                        is_match=True,
                    )
                )
                matched = True
                break

            if not matched:
                unmatched_pred.append(pred_doc)

        unmatched_gold.extend(
            gold_doc
            for gold_index, gold_doc in enumerate(gold_items)
            if gold_index not in used_gold
        )

    return matches, unmatched_pred, unmatched_gold


def greedy_match(
    pred_docs: list[str],
    gold_docs: list[str],
    pred_embeddings: list[list[float]],
    gold_embeddings: list[list[float]],
    threshold: float = DEFAULT_THRESHOLD,
) -> DocumentScores:
    if not pred_docs and not gold_docs:
        return DocumentScores(
            precision=1.0,
            recall=1.0,
            f1=1.0,
            n_pred=0,
            n_gold=0,
            n_matches=0,
        )

    if not pred_docs or not gold_docs:
        return DocumentScores(
            precision=0.0,
            recall=0.0,
            f1=0.0,
            n_pred=len(pred_docs),
            n_gold=len(gold_docs),
            n_matches=0,
            unmatched_pred=list(pred_docs),
            unmatched_gold=list(gold_docs),
        )

    used_gold: set[int] = set()
    matches: list[DocumentMatch] = []
    matched_pred_indices: set[int] = set()

    for pred_idx, pred_embedding in enumerate(pred_embeddings):
        best_score = -1.0
        best_gold_idx = -1

        for gold_idx, gold_embedding in enumerate(gold_embeddings):
            if gold_idx in used_gold:
                continue
            if not documents_compatible(pred_docs[pred_idx], gold_docs[gold_idx]):
                continue
            score = cosine_similarity(pred_embedding, gold_embedding)
            if score > best_score:
                best_score = score
                best_gold_idx = gold_idx

        is_match = best_gold_idx >= 0 and best_score >= threshold
        if is_match:
            used_gold.add(best_gold_idx)
            matched_pred_indices.add(pred_idx)
            matches.append(
                DocumentMatch(
                    pred_doc=pred_docs[pred_idx],
                    gold_doc=gold_docs[best_gold_idx],
                    similarity=best_score,
                    is_match=True,
                )
            )

    n_pred = len(pred_docs)
    n_gold = len(gold_docs)
    n_matches = len(matches)
    precision = n_matches / n_pred if n_pred else 0.0
    recall = n_matches / n_gold if n_gold else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    unmatched_pred = [
        pred_docs[index]
        for index in range(n_pred)
        if index not in matched_pred_indices
    ]
    unmatched_gold = [
        gold_docs[index]
        for index in range(n_gold)
        if index not in used_gold
    ]

    return DocumentScores(
        precision=precision,
        recall=recall,
        f1=f1,
        n_pred=n_pred,
        n_gold=n_gold,
        n_matches=n_matches,
        matches=matches,
        unmatched_pred=unmatched_pred,
        unmatched_gold=unmatched_gold,
    )


def evaluate_documents(
    entries: list[dict[str, Any]],
    embedding_model: Any,
    threshold: float = DEFAULT_THRESHOLD,
    require_full_permit_match: bool = False,
    full_match_components: list[str] | None = None,
) -> dict[str, Any]:
    if full_match_components is None:
        full_match_components = GLOBAL_MATCH_COMPONENTS

    valid_entries = []
    skipped = 0
    skipped_empty_gold = 0
    skipped_permit_mismatch = 0

    for index, entry in enumerate(entries):
        pred_docs = extract_documents(entry.get("response", {}))
        gold_docs = extract_documents(entry.get("golden_standard", {}))
        profile = entry.get("profile", {})
        permit_scores = compute_component_scores(
            entry.get("response", {}).get("general_recommendation"),
            entry.get("golden_standard", {}).get("general_recommendation"),
        )
        full_permit_match = all(
            permit_scores[component]["match"] for component in full_match_components
        )

        if not gold_docs:
            skipped += 1
            skipped_empty_gold += 1
            continue

        if require_full_permit_match and not full_permit_match:
            skipped += 1
            skipped_permit_mismatch += 1
            continue

        rule_matches, remaining_pred_docs, remaining_gold_docs = rule_based_match(
            pred_docs,
            gold_docs,
        )

        valid_entries.append(
            {
                "idx": index,
                "filename": profile.get("filename"),
                "nationality": profile.get("nationality"),
                "pred_docs": pred_docs,
                "gold_docs": gold_docs,
                "remaining_pred_docs": remaining_pred_docs,
                "remaining_gold_docs": remaining_gold_docs,
                "rule_matches": rule_matches,
                "full_permit_match": full_permit_match,
                "permit_scores": permit_scores,
            }
        )

    all_texts: list[str] = []
    ranges: list[tuple[int, int, int, int]] = []

    for entry in valid_entries:
        pred_start = len(all_texts)
        all_texts.extend(entry["remaining_pred_docs"])
        pred_end = len(all_texts)
        gold_start = len(all_texts)
        all_texts.extend(entry["remaining_gold_docs"])
        gold_end = len(all_texts)
        ranges.append((pred_start, pred_end, gold_start, gold_end))

    all_embeddings = encode_documents(all_texts, embedding_model)

    per_profile = []
    all_precision = []
    all_recall = []
    all_f1 = []

    for entry, (pred_start, pred_end, gold_start, gold_end) in zip(valid_entries, ranges):
        pred_embeddings = all_embeddings[pred_start:pred_end]
        gold_embeddings = all_embeddings[gold_start:gold_end]

        scores = greedy_match(
            pred_docs=entry["remaining_pred_docs"],
            gold_docs=entry["remaining_gold_docs"],
            pred_embeddings=pred_embeddings,
            gold_embeddings=gold_embeddings,
            threshold=threshold,
        )

        all_matches = entry["rule_matches"] + scores.matches
        n_pred_total = len(entry["pred_docs"])
        n_gold_total = len(entry["gold_docs"])
        n_matches_total = len(all_matches)
        precision = n_matches_total / n_pred_total if n_pred_total else 0.0
        recall = n_matches_total / n_gold_total if n_gold_total else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        combined_scores = DocumentScores(
            precision=precision,
            recall=recall,
            f1=f1,
            n_pred=n_pred_total,
            n_gold=n_gold_total,
            n_matches=n_matches_total,
            matches=all_matches,
            unmatched_pred=scores.unmatched_pred,
            unmatched_gold=scores.unmatched_gold,
        )

        all_precision.append(combined_scores.precision)
        all_recall.append(combined_scores.recall)
        all_f1.append(combined_scores.f1)

        per_profile.append(
            {
                "idx": entry["idx"],
                "filename": entry["filename"],
                "nationality": entry["nationality"],
                "full_permit_match": entry["full_permit_match"],
                "pred_docs": entry["pred_docs"],
                "gold_docs": entry["gold_docs"],
                "permit_scores": entry["permit_scores"],
                "scores": asdict(combined_scores),
            }
        )

    total = len(per_profile)
    model_name = getattr(embedding_model, "model_name_or_path", None) or getattr(
        embedding_model, "_model_card_vars", {}
    ).get("model_name", DEFAULT_MODEL_NAME)
    aggregated = {
        "precision": sum(all_precision) / total if total else 0.0,
        "recall": sum(all_recall) / total if total else 0.0,
        "f1": sum(all_f1) / total if total else 0.0,
        "n_evaluated": total,
        "n_skipped": skipped,
        "n_skipped_empty_gold": skipped_empty_gold,
        "n_skipped_permit_mismatch": skipped_permit_mismatch,
        "threshold": threshold,
        "embedding_model": str(model_name),
        "require_full_permit_match": require_full_permit_match,
        "full_match_components": full_match_components,
    }

    return {
        "aggregated": aggregated,
        "per_profile": per_profile,
    }


def calibrate_threshold(
    entries: list[dict[str, Any]],
    embedding_model: Any,
    thresholds: list[float],
    require_full_permit_match: bool = False,
    full_match_components: list[str] | None = None,
) -> dict[str, Any]:
    results = {}
    for threshold in thresholds:
        evaluation = evaluate_documents(
            entries,
            embedding_model,
            threshold=threshold,
            require_full_permit_match=require_full_permit_match,
            full_match_components=full_match_components,
        )
        results[str(threshold)] = evaluation["aggregated"]
        print(
            f"seuil={threshold:.2f} | "
            f"P={evaluation['aggregated']['precision']:.3f} | "
            f"R={evaluation['aggregated']['recall']:.3f} | "
            f"F1={evaluation['aggregated']['f1']:.3f}"
        )
    return results


def report(results: dict[str, Any], show_matches: bool = False) -> None:
    aggregated = results["aggregated"]
    print("=" * 65)
    print("EVALUATION DOCUMENTS - soft matching bge-m3")
    print("=" * 65)
    print(f"Profils evalues : {aggregated['n_evaluated']}")
    print(f"Gold vides ignores : {aggregated['n_skipped_empty_gold']}")
    print(f"Titres non matchés ignores : {aggregated['n_skipped_permit_mismatch']}")
    print(f"Total ignores : {aggregated['n_skipped']}")
    print(f"Seuil cosinus : {aggregated['threshold']}")
    print(
        f"Filtre titre exact : {aggregated['require_full_permit_match']} "
        f"({', '.join(aggregated['full_match_components'])})"
    )
    print()
    print(f"{'Metrique':<15} {'Valeur':>10}")
    print("-" * 30)
    print(f"{'Precision':<15} {aggregated['precision']:>10.3f}")
    print(f"{'Recall':<15} {aggregated['recall']:>10.3f}")
    print(f"{'F1':<15} {aggregated['f1']:>10.3f}")
    print("=" * 65)

    print(
        f"\n{'#':<4} {'Filename':<28} {'Nationalite':<22} "
        f"{'P':>6} {'R':>6} {'F1':>6} {'pred':>5} {'gold':>5} {'match':>5}"
    )
    print("-" * 95)

    for profile in results["per_profile"]:
        scores = profile["scores"]
        print(
            f"{profile['idx']:<4} {str(profile['filename'] or '-'): <28} "
            f"{str(profile['nationality'] or '-'): <22} "
            f"{scores['precision']:>6.3f} {scores['recall']:>6.3f} "
            f"{scores['f1']:>6.3f} {scores['n_pred']:>5} "
            f"{scores['n_gold']:>5} {scores['n_matches']:>5}"
        )

        if show_matches:
            for match in scores["matches"]:
                print(
                    f"       + [{match['similarity']:.2f}] "
                    f"{match['pred_doc'][:40]:<40} <-> {match['gold_doc'][:40]}"
                )
            for doc in scores["unmatched_pred"]:
                print(f"       - pred non matche : {doc[:80]}")
            for doc in scores["unmatched_gold"]:
                print(f"       - gold non retrouve : {doc[:80]}")


def load_entries(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, list):
        raise TypeError("Input JSON must contain a list of annotated profiles.")
    return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate generated required documents against golden standards."
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        default="data/qwen35_27b_final_output_annotated_profiles.json",
        help="Annotated profiles JSON containing response and golden_standard.",
    )
    parser.add_argument(
        "--output",
        help="Optional path to save the evaluation results as JSON.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Cosine threshold for a document match. Default: {DEFAULT_THRESHOLD}.",
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help=f"Embedding model name. Default: {DEFAULT_MODEL_NAME}.",
    )
    parser.add_argument(
        "--show-matches",
        action="store_true",
        help="Print matched and unmatched documents per profile.",
    )
    parser.add_argument(
        "--calibrate-thresholds",
        nargs="+",
        type=float,
        help="Run threshold calibration instead of a single evaluation.",
    )
    parser.add_argument(
        "--require-full-permit-match",
        action="store_true",
        help=(
            "Only evaluate documents for profiles whose permit recommendation "
            "matches the golden standard on the selected components."
        ),
    )
    parser.add_argument(
        "--full-match-components",
        nargs="+",
        choices=GLOBAL_MATCH_COMPONENTS,
        default=GLOBAL_MATCH_COMPONENTS,
        help=(
            "Subset of permit components that must be true to consider the permit "
            "as matching before evaluating documents."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    entries = load_entries(args.input_path)

    print(f"Loading embedding model {args.model_name}...")
    embedding_model = SentenceTransformer(args.model_name)

    if args.calibrate_thresholds:
        results = calibrate_threshold(
            entries,
            embedding_model,
            thresholds=args.calibrate_thresholds,
            require_full_permit_match=args.require_full_permit_match,
            full_match_components=args.full_match_components,
        )
        if args.output:
            output_path = Path(args.output)
            with open(output_path, "w", encoding="utf-8") as handle:
                json.dump(results, handle, ensure_ascii=False, indent=4)
                handle.write("\n")
            print(f"Results written to {output_path}")
        return 0

    results = evaluate_documents(
        entries,
        embedding_model,
        threshold=args.threshold,
        require_full_permit_match=args.require_full_permit_match,
        full_match_components=args.full_match_components,
    )
    report(results, show_matches=args.show_matches)

    if args.output:
        output_path = Path(args.output)
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=4)
            handle.write("\n")
        print(f"Results written to {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
