import argparse
import json
import re
from pathlib import Path
from typing import Any, Optional, Tuple


CURATION_DIR = Path("data/curation")


def load_json(path: str) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def parse_bulleted_section(content: str) -> list[str]:
    items = []
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            items.append(stripped[2:].strip())
    return items


def parse_curation_text(text: str) -> dict[str, Any]:
    text = text.strip()
    if not text:
        return {
            "general_recommendation": None,
            "required_documents": [],
            "legal_citations": [],
            "legal_citations_by_step": {},
        }

    sections: dict[str, list[str]] = {}
    current_section: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()

        if stripped in {"# General recommendation:", "# General recommandation:"}:
            current_section = "general_recommendation"
            sections[current_section] = []
            continue
        if stripped in {
            "## Required documents:",
            "# Required documents:",
            "## Recommended documents:",
            "# Recommended documents:",
        }:
            current_section = "required_documents"
            sections[current_section] = []
            continue
        if stripped == "## Legal basis:":
            current_section = "legal_citations"
            sections[current_section] = []
            continue

        if current_section is not None:
            sections[current_section].append(line)

    general_recommendation = " ".join(
        line.strip() for line in sections.get("general_recommendation", []) if line.strip()
    ) or None
    required_documents = parse_bulleted_section(
        "\n".join(sections.get("required_documents", []))
    )
    legal_citations = parse_bulleted_section(
        "\n".join(sections.get("legal_citations", []))
    )

    return {
        "general_recommendation": general_recommendation,
        "required_documents": required_documents,
        "legal_citations": legal_citations,
        "legal_citations_by_step": {},
    }


def build_golden_standard(filename: str, curation_dir: Path) -> dict[str, Any]:
    curation_path = curation_dir / filename
    if not curation_path.exists():
        raise FileNotFoundError(f"Missing curation file: {curation_path}")
    return parse_curation_text(curation_path.read_text(encoding="utf-8"))


def _coerce_general_recommendation(value: Any) -> Tuple[Optional[str], Optional[str]]:
    if value is None:
        return None, None
    if isinstance(value, str):
        cleaned = value.strip()
        return (cleaned or None), None
    if isinstance(value, dict):
        recommendation = None
        for key in ("permit_type", "general_recommendation", "recommendation", "title"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                recommendation = candidate.strip()
                break
        nested_justification = value.get("justification")
        if not isinstance(nested_justification, str) or not nested_justification.strip():
            nested_justification = None
        else:
            nested_justification = nested_justification.strip()
        return recommendation, nested_justification

    cleaned = str(value).strip()
    return (cleaned or None), None


def _coerce_required_documents(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []

    documents: list[str] = []
    for item in value:
        if isinstance(item, str):
            cleaned = item.strip()
            if cleaned:
                documents.append(cleaned)
            continue

        if isinstance(item, dict):
            doc_type = item.get("document_type")
            details = item.get("details")
            if isinstance(doc_type, str) and isinstance(details, str):
                combined = f"{doc_type.strip()} : {details.strip()}"
                documents.append(combined)
                continue
            if isinstance(doc_type, str) and doc_type.strip():
                documents.append(doc_type.strip())
                continue
            if isinstance(details, str) and details.strip():
                documents.append(details.strip())

    return documents


def _coerce_legal_citations(response: dict[str, Any]) -> list[str]:
    citations = response.get("legal_citations")
    if isinstance(citations, list):
        cleaned_citations = [
            citation.strip()
            for citation in citations
            if isinstance(citation, str) and citation.strip()
        ]
        if cleaned_citations:
            return cleaned_citations

    legal_justifications = response.get("legal_justifications")
    if not isinstance(legal_justifications, dict):
        return []

    derived: list[str] = []

    ceseda_articles = legal_justifications.get("ceseda_articles")
    if isinstance(ceseda_articles, list):
        for article in ceseda_articles:
            if not isinstance(article, dict):
                continue
            article_code = article.get("article_code")
            if isinstance(article_code, str) and article_code.strip():
                derived.append(f"Article {article_code.strip()} | CESEDA")

    code_du_travail_articles = legal_justifications.get("code_du_travail_articles")
    if isinstance(code_du_travail_articles, list):
        for article in code_du_travail_articles:
            if not isinstance(article, dict):
                continue
            article_code = article.get("article_code")
            if isinstance(article_code, str) and article_code.strip():
                derived.append(f"Article {article_code.strip()} | Code du Travail")

    service_public_guidelines = legal_justifications.get("service_public_guidelines")
    if isinstance(service_public_guidelines, list):
        for guideline in service_public_guidelines:
            if not isinstance(guideline, dict):
                continue
            url = guideline.get("url")
            if not isinstance(url, str):
                continue
            match = re.search(r"/(F\d+)", url)
            if match:
                derived.append(f"{match.group(1)} | Service-Public")
            else:
                cleaned_url = url.strip()
                if cleaned_url:
                    derived.append(cleaned_url)

    return derived


def normalize_response(response: Any) -> Any:
    if not isinstance(response, dict):
        return response

    general_recommendation, nested_justification = _coerce_general_recommendation(
        response.get("general_recommendation")
    )
    justification = response.get("justification")
    if not isinstance(justification, str) or not justification.strip():
        justification = nested_justification
    else:
        justification = justification.strip()

    normalized_response = {
        "general_recommendation": general_recommendation,
        "justification": justification,
        "required_documents": _coerce_required_documents(response.get("required_documents")),
        "legal_citations": _coerce_legal_citations(response),
        "legal_citations_by_step": response.get("legal_citations_by_step", {}) or {},
    }

    return normalized_response


def inject_golden_standards(
    records: list[dict[str, Any]],
    curation_dir: Path,
) -> tuple[list[dict[str, Any]], int, int]:
    updated_records = []
    updated_count = 0
    skipped_count = 0

    for record in records:
        profile = record.get("profile", {})
        filename = profile.get("filename")
        if not filename:
            skipped_count += 1
            continue

        curation_path = curation_dir / filename
        if not curation_path.exists():
            skipped_count += 1
            continue

        golden_standard = build_golden_standard(filename, curation_dir)
        normalized_record = dict(record)
        if "response" in normalized_record:
            normalized_record["response"] = normalize_response(normalized_record["response"])

        ordered_record: dict[str, Any] = {}
        for key, value in normalized_record.items():
            if key == "golden_standard":
                continue
            ordered_record[key] = value
            if key == "response":
                ordered_record["golden_standard"] = golden_standard

        if "response" not in normalized_record:
            ordered_record["golden_standard"] = golden_standard

        updated_records.append(ordered_record)
        updated_count += 1

    return updated_records, updated_count, skipped_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inject golden_standard objects into annotated profile output."
    )
    parser.add_argument(
        "--annotated",
        default="data/qwen35_27b_final_output_annotated_profiles.json",
        help="Annotated output JSON to enrich.",
    )
    parser.add_argument(
        "--curation-dir",
        default=str(CURATION_DIR),
        help="Directory containing curated response files.",
    )
    parser.add_argument(
        "--output",
        help="Destination JSON path. Defaults to in-place update of --annotated.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = load_json(args.annotated)
    if not isinstance(records, list):
        raise TypeError("--annotated must contain a JSON list of records.")

    updated_records, updated_count, skipped_count = inject_golden_standards(
        records=records,
        curation_dir=Path(args.curation_dir),
    )

    output_path = args.output or args.annotated
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(updated_records, handle, ensure_ascii=False, indent=4)
        handle.write("\n")

    print(f"Injected golden_standard into {updated_count} record(s).")
    print(f"Skipped {skipped_count} record(s) without usable filename/curation match.")
    print(f"Output written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
