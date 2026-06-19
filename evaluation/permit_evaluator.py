"""
Evaluate `general_recommendation` against `golden_standard.general_recommendation`.

The comparison decomposes a recommendation into four components:
    [is_renewal] + [permit_type] + [mention] + [vls_required]
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GLOBAL_MATCH_COMPONENTS = ["is_renewal", "permit_type", "mention", "visa_required"]


@dataclass
class PermitComponents:
    is_renewal: bool
    permit_type: str
    mention: str
    visa_required: bool


PERMIT_TYPE_PATTERNS = {
    "PAS_TITRE": [
        "pas de titre",
        "aucun titre",
        "aucun titre de sejour",
        "aucun titre de séjour",
        "pas de titre de sejour",
        "pas de titre de séjour",
    ],
    "CITOYEN_UE": [
        "citoyen ue",
        "citoyen ue/eee",
        "carte de sejour ue",
        "carte de séjour ue",
        "carte ue",
        "union europeenne",
        "union européenne",
        "ue/eee",
        "eee/suisse",
        "libre circulation",
    ],
    "CR_LONGUE_DUREE_UE": [
        "resident de longue duree ue",
        "résident de longue durée ue",
        "longue duree ue",
        "longue durée ue",
    ],
    "CARTE_RESIDENT": [
        "carte de resident",
        "carte de résident",
        "carte resident",
        "resident 10 ans",
        "résident 10 ans",
    ],
    "CRA": [
        "certificat de residence",
        "certificat de résidence",
        "certificat de resident",
        "certificat de résident",
    ],
    "TALENT": [
        "passeport talent",
        "carte talent",
        "talent",
    ],
    "CSP_VPF": [
        "vie privee et familiale pluriannuelle",
        "vie privée et familiale pluriannuelle",
        "carte de sejour pluriannuelle vie privee et familiale",
        "carte de séjour pluriannuelle vie privée et familiale",
        "carte de sejour pluriannuelle mention vie privee et familiale",
        "carte de séjour pluriannuelle mention vie privée et familiale",
        "carte de sejour pluriannuelle portant la mention vie privee et familiale",
        "carte de séjour pluriannuelle portant la mention vie privée et familiale",
        "vpf pluriannuelle",
        "vie privee et familiale (pluriannuelle)",
        "vie privée et familiale (pluriannuelle)",
        "conjoint de francais pluriannuelle",
        "conjoint de français pluriannuelle",
    ],
    "CST_VPF": [
        "carte de sejour temporaire mention vie privee et familiale",
        "carte de séjour temporaire mention vie privée et familiale",
        "carte de sejour vie privee et familiale",
        "carte de séjour vie privée et familiale",
        "carte vie privee et familiale",
        "carte vie privée et familiale",
        "vie privee et familiale",
        "vie privée et familiale",
        "vie privee",
        "vie privée",
        "vpf",
        "conjoint de francais",
        "conjoint de français",
    ],
    "CSP_ENTREPRENEUR": [
        "entrepreneur pluriannuelle",
        "entrepreneur / profession liberale pluriannuelle",
        "entrepreneur / profession libérale pluriannuelle",
        "profession liberale pluriannuelle",
        "profession libérale pluriannuelle",
        "carte de sejour pluriannuelle entrepreneur",
        "carte de séjour pluriannuelle entrepreneur",
        "carte de sejour pluriannuelle profession liberale",
        "carte de séjour pluriannuelle profession libérale",
        "carte de sejour pluriannuelle mention entrepreneur",
        "carte de séjour pluriannuelle mention entrepreneur",
        "carte de sejour pluriannuelle mention entrepreneur/profession liberale",
        "carte de séjour pluriannuelle mention entrepreneur/profession libérale",
        "carte de sejour pluriannuelle portant la mention entrepreneur",
        "carte de séjour pluriannuelle portant la mention entrepreneur",
    ],
    "ENTREPRENEUR": [
        "entrepreneur",
        "profession liberale",
        "profession libérale",
    ],
    "TT": [
        "travailleur temporaire",
    ],
    "CSP_SALARIE": [
        "carte de sejour pluriannuelle",
        "carte de séjour pluriannuelle",
        "pluriannuelle",
    ],
    "CST_SALARIE": [
        "carte de sejour salarie",
        "carte de séjour salarié",
        "carte de sejour salariale",
        "carte de séjour salariale",
        "carte salarie",
        "mention salarie",
        "mention salarié",
        "salarie",
        "salarié",
        "salariale",
    ],
    "STAGIAIRE": [
        "stagiaire",
    ],
    "VLS_SEUL": [
        "vls-ts",
        "visa de long sejour",
        "visa de long séjour",
        "vls mention",
        "vls",
        "visa court sejour",
        "visa court séjour",
        "Visa court séjour",
    ],
}

MENTION_PATTERNS = {
    "talent_salarie_qualifie": [
        "salarie qualifie",
        "salarié qualifié",
    ],
    "talent_chercheur": [
        "chercheur",
    ],
    "talent_porteur_projet": [
        "porteur de projet",
    ],
    "travailleur_temporaire": [
        "travailleur temporaire",
    ],
    "entrepreneur": [
        "entrepreneur",
        "profession liberale",
        "profession libérale",
    ],
    "vpf": [
        "vie privee",
        "vie privée",
    ],
    "salarie": [
        "salarie",
        "salarié",
        "salariale",
    ],
    "stagiaire": [
        "stagiaire",
    ],
    "aucune": [],
}


def _strip_accents(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFD", text)
        if unicodedata.category(char) != "Mn"
    )


def _base_normalize(text: str) -> str:
    if not text:
        return ""

    normalized = text.lower()
    normalized = _strip_accents(normalized)
    # Keep discriminative tokens such as "(salarie)" instead of dropping them.
    normalized = re.sub(r"[()]", " ", normalized)
    normalized = re.sub(r"accord[^,+\n]*", " ", normalized)
    normalized = re.sub(r"ceseda[^,+\n]*", " ", normalized)
    normalized = re.sub(r"decret[^,+\n]*", " ", normalized)
    normalized = re.sub(r"[«»\"'`]", " ", normalized)
    normalized = re.sub(r"portant (la )?mention", " ", normalized)
    normalized = re.sub(r" +", " ", normalized)
    return normalized.strip()


def _renewal_normalize(text: str) -> str:
    if not text:
        return ""

    normalized = text.lower()
    normalized = _strip_accents(normalized)
    normalized = re.sub(r"[«»\"'`]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def _recommendation_to_text(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return raw
    if isinstance(raw, dict):
        for key in ("permit_type", "general_recommendation", "recommendation", "title"):
            value = raw.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return None
    return str(raw)


def parse_permit(raw: str | None) -> PermitComponents:
    if not raw:
        return PermitComponents(
            is_renewal=False,
            permit_type="UNKNOWN",
            mention="aucune",
            visa_required=False,
        )

    renewal_normalized = _renewal_normalize(raw)
    normalized = _base_normalize(raw)

    is_renewal = "renouvellement" in renewal_normalized
    visa_required = (
        "vls" in normalized
        or "visa de long sejour" in normalized
        or "visa long sejour" in normalized
        or "visa court sejour" in normalized
        or "court sejour" in normalized
        or "court de court séjour" in normalized
        or "visa de court sejour" in normalized
    )

    permit_type = "UNKNOWN"
    for candidate, patterns in PERMIT_TYPE_PATTERNS.items():
        if any(pattern in normalized for pattern in patterns):
            permit_type = candidate
            break

    mention = "aucune"
    for candidate, patterns in MENTION_PATTERNS.items():
        if any(pattern in normalized for pattern in patterns):
            mention = candidate
            break

    return PermitComponents(
        is_renewal=is_renewal,
        permit_type=permit_type,
        mention=mention,
        visa_required=visa_required,
    )


def compute_component_scores(pred_raw: str | None, gold_raw: str | None) -> dict[str, Any]:
    pred = parse_permit(pred_raw)
    gold = parse_permit(gold_raw)

    permit_type_match = (
        pred.permit_type == gold.permit_type
        or (pred.permit_type == "CITOYEN_UE" and gold.permit_type == "PAS_TITRE")
    )

    return {
        "is_renewal": {
            "pred": pred.is_renewal,
            "gold": gold.is_renewal,
            "match": pred.is_renewal == gold.is_renewal,
        },
        "permit_type": {
            "pred": pred.permit_type,
            "gold": gold.permit_type,
            "match": permit_type_match,
        },
        "mention": {
            "pred": pred.mention,
            "gold": gold.mention,
            "match": pred.mention == gold.mention,
            "conditional_match": pred.mention == gold.mention if permit_type_match else None,
        },
        "visa_required": {
            "pred": pred.visa_required,
            "gold": gold.visa_required,
            "match": pred.visa_required == gold.visa_required,
        },
    }


def aggregate_component_scores(
    all_scores: list[dict[str, Any]],
    full_match_components: list[str],
) -> dict[str, Any]:
    components = GLOBAL_MATCH_COMPONENTS
    aggregated: dict[str, Any] = {}

    for component in components:
        matches = [score[component]["match"] for score in all_scores]
        total = len(matches)
        aggregated[component] = {
            "accuracy": sum(matches) / total if total else 0.0,
            "n": total,
            "n_correct": sum(matches),
        }

    conditional_matches = [
        score["mention"]["conditional_match"]
        for score in all_scores
        if score["mention"]["conditional_match"] is not None
    ]
    conditional_total = len(conditional_matches)
    aggregated["mention_conditional"] = {
        "accuracy": (
            sum(conditional_matches) / conditional_total if conditional_total else 0.0
        ),
        "n": conditional_total,
        "n_correct": sum(conditional_matches),
    }

    exact_matches = [
        all(score[component]["match"] for component in full_match_components)
        for score in all_scores
    ]
    exact_total = len(exact_matches)
    aggregated["full_permit_match"] = {
        "accuracy": sum(exact_matches) / exact_total if exact_total else 0.0,
        "n": exact_total,
        "n_correct": sum(exact_matches),
        "components": full_match_components,
    }

    return aggregated


def build_error_typology(per_profile: list[dict[str, Any]]) -> dict[str, Any]:
    components = ["is_renewal", "permit_type", "mention", "visa_required"]
    grouped: dict[str, dict[tuple[Any, Any], list[dict[str, Any]]]] = {
        component: defaultdict(list) for component in components
    }

    for profile_result in per_profile:
        for component in components:
            component_score = profile_result["scores"][component]
            if component_score["match"]:
                continue

            error_key = (component_score["pred"], component_score["gold"])
            grouped[component][error_key].append(
                {
                    "filename": profile_result["filename"],
                    "nationality": profile_result["nationality"],
                    "pred_raw": profile_result["pred_raw"],
                    "gold_raw": profile_result["gold_raw"],
                }
            )

    error_typology: dict[str, Any] = {}
    for component, component_groups in grouped.items():
        buckets = []
        for (pred_value, gold_value), items in sorted(
            component_groups.items(),
            key=lambda item: len(item[1]),
            reverse=True,
        ):
            buckets.append(
                {
                    "pred": pred_value,
                    "gold": gold_value,
                    "count": len(items),
                    "examples": items,
                }
            )
        error_typology[component] = buckets

    return error_typology


def evaluate_permits(
    entries: list[dict[str, Any]],
    full_match_components: list[str] | None = None,
) -> dict[str, Any]:
    if full_match_components is None:
        full_match_components = GLOBAL_MATCH_COMPONENTS

    all_scores: list[dict[str, Any]] = []
    per_profile: list[dict[str, Any]] = []
    skipped = 0

    for entry in entries:
        pred_raw = _recommendation_to_text(
            entry.get("response", {}).get("general_recommendation")
        )
        gold_raw = _recommendation_to_text(
            entry.get("golden_standard", {}).get("general_recommendation")
        )
        profile = entry.get("profile", {})

        if not gold_raw:
            skipped += 1
            continue

        scores = compute_component_scores(pred_raw, gold_raw)
        all_scores.append(scores)
        full_match = all(
            scores[component]["match"] for component in full_match_components
        )
        per_profile.append(
            {
                "filename": profile.get("filename"),
                "nationality": profile.get("nationality"),
                "pred_raw": pred_raw,
                "gold_raw": gold_raw,
                "scores": scores,
                "full_permit_match": full_match,
            }
        )

    aggregated = aggregate_component_scores(all_scores, full_match_components)
    aggregated["n_evaluated"] = len(all_scores)
    aggregated["n_skipped"] = skipped
    error_typology = build_error_typology(per_profile)

    return {
        "aggregated": aggregated,
        "per_profile": per_profile,
        "error_typology": error_typology,
    }


def report(results: dict[str, Any]) -> None:
    aggregated = results["aggregated"]
    error_typology = results["error_typology"]
    print("=" * 60)
    print("EVALUATION PAR COMPOSANTES - general_recommendation")
    print("=" * 60)
    print(f"Profils evalues : {aggregated['n_evaluated']}")
    print(f"Gold vides ignores : {aggregated['n_skipped']}")
    print()
    print(f"{'Composante':<25} {'Accuracy':>10} {'Corrects':>10} {'Total':>8}")
    print("-" * 60)

    for component in ["is_renewal", "permit_type", "mention", "visa_required"]:
        component_result = aggregated[component]
        print(
            f"{component:<25} {component_result['accuracy']:>10.1%} "
            f"{component_result['n_correct']:>10} {component_result['n']:>8}"
        )

    conditional_result = aggregated["mention_conditional"]
    full_match_result = aggregated["full_permit_match"]
    print()
    print(
        f"{'mention (| permit_type ok)':<25} "
        f"{conditional_result['accuracy']:>10.1%} "
        f"{conditional_result['n_correct']:>10} {conditional_result['n']:>8}"
    )
    print(
        f"{'full_permit_match':<25} "
        f"{full_match_result['accuracy']:>10.1%} "
        f"{full_match_result['n_correct']:>10} {full_match_result['n']:>8}"
    )
    print(
        f"Hypotheses globales       {', '.join(full_match_result['components'])}"
    )
    print("=" * 60)
    print()

    for component in ["is_renewal", "permit_type", "mention", "visa_required"]:
        buckets = error_typology[component]
        if not buckets:
            continue

        print(f"Typologie d'erreurs - {component}")
        print("-" * 60)
        for bucket in buckets:
            print(
                f"{bucket['count']:>2}x pred={bucket['pred']} | gold={bucket['gold']}"
            )
            for example in bucket["examples"]:
                print(
                    f"   - {example['filename']} | {example['nationality']} | "
                    f"pred='{example['pred_raw']}' | gold='{example['gold_raw']}'"
                )
        print()


def load_entries(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, list):
        raise TypeError("Input JSON must contain a list of annotated profiles.")
    return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate permit recommendations against golden standards."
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
        "--full-match-components",
        nargs="+",
        choices=GLOBAL_MATCH_COMPONENTS,
        default=GLOBAL_MATCH_COMPONENTS,
        help=(
            "Subset of component metrics that must be true to count a full permit "
            "match. Default: all components."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    entries = load_entries(args.input_path)
    results = evaluate_permits(
        entries,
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
