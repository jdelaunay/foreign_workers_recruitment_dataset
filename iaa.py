"""
IAA (Inter-Annotator Agreement) analysis for INCEpTION UIMA CAS JSON exports.

Annotation layers:
- webanno.custom.Documentannotation: Validdocument, Commentary
- webanno.custom.Generalannotation: Commentary
- webanno.custom.Tokenlevel: Invalidsource, Sourcecommentary
"""

import re
import json
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict
from itertools import combinations
from sklearn.metrics import cohen_kappa_score


ANNOTATION_DIR = Path("data/project-admin-2026-05-19-124144/annotation")

CUSTOM_TYPES = {
    "webanno.custom.Documentannotation",
    "webanno.custom.Generalannotation",
    "webanno.custom.Tokenlevel",
}


def _parse_legal_ref(text):
    """Return (source, article_code) from a legal basis line."""
    clean = re.sub(r'\s*\[.*?\](\s*\(Similarité\s*:[^)]*\))?', '', text).strip()

    if re.match(r'^https?://', clean):
        return None, None

    m = re.match(r'^(F\d+)\s*\|', clean)
    if m:
        return 'Service-Public', m.group(1)

    m = re.match(r'^Code du [Tt]ravail\s+(?:Articles?\s+)?(.+?)(?:\s+[-–:]\s+|\s*$)', clean)
    if m:
        return 'Code du Travail', m.group(1).strip()

    m = re.match(r'^CESEDA\s+(?:Articles?\s+)?(.+?)(?:\s+[-–:]\s+|\s*$)', clean)
    if m:
        return 'CESEDA', m.group(1).strip()

    m = re.match(r'^Service-?Public\s+(F\d+)', clean, re.IGNORECASE)
    if m:
        return 'Service-Public', m.group(1)

    if re.match(r'^Accord\b', clean, re.IGNORECASE):
        decree = re.split(r'\s+[-–:]\s+', clean, maxsplit=1)[0].strip()
        return 'Accord Bilatéral', decree

    m = re.match(r'^(Directive\s+\S+)', clean, re.IGNORECASE)
    if m:
        return 'Directive', m.group(1)

    for prefix in ('Arrêté', 'Décret'):
        if clean.startswith(prefix):
            decree = re.split(r'\s+[-–:|]\s+', clean, maxsplit=1)[0].strip()
            return prefix, decree

    m = re.match(r'^(Annexe\s+\S+)', clean)
    if m:
        return 'CESEDA', m.group(1)

    m = re.match(r'^(?:Articles?\s+)?([^\|]+?)\s*\|\s*(.+)', clean)
    if m:
        code_part = m.group(1).strip()
        source_raw = m.group(2).strip().lower()
        if re.match(r'^[A-Z][A-Z0-9.\s-]*\d', code_part, re.IGNORECASE):
            if 'ceseda' in source_raw:
                source = 'CESEDA'
            elif 'travail' in source_raw:
                source = 'Code du Travail'
            elif 'service' in source_raw:
                source = 'Service-Public'
            elif 'accord' in source_raw or 'bilat' in source_raw:
                source = 'Accord Bilatéral'
            elif 'directive' in source_raw:
                source = 'Directive'
            else:
                source = None
            return source, code_part

    return None, clean


def _norm_rec(s):
    if s is None:
        return s
    s = re.sub(r'\s*##.*', '', s).strip()
    s = re.sub(r'\bVLS-TS\s*\+?\s*', '', s).strip()
    s = re.sub(r'\bPasseport talent\b', 'Carte de séjour pluriannuelle talent', s, flags=re.IGNORECASE)
    s = re.sub(r'\s*-\s*', '-', s)
    s_lower = s.lower()
    has_renouvellement = bool(re.search(r'\brenouvellement\b', s_lower))
    if ('carte de séjour' in s_lower and 'salarié' in s_lower
            and 'salarié qualifié' not in s_lower and 'pluriannuelle' not in s_lower):
        s = "Carte de séjour temporaire mention 'salarié'"
    if ('carte de séjour' in s_lower and 'salarié' in s_lower
            and 'pluriannuelle' in s_lower
            and 'talent' not in s_lower and 'salarié qualifié' not in s_lower):
        s = "Carte de séjour pluriannuelle mention 'salarié'"
    if ('carte de séjour' in s_lower and 'vie privée' in s_lower
            and 'pluriannuelle' not in s_lower):
        s = "Carte de séjour temporaire mention 'vie privée et familiale'"
    if ('carte de séjour' in s_lower and 'vie privée' in s_lower
            and 'pluriannuelle' in s_lower):
        s = "Carte de séjour pluriannuelle mention 'vie privée et familiale'"
    if ('carte de séjour' in s_lower
            and ('entrepreneur' in s_lower or 'profession libérale' in s_lower)
            and 'pluriannuelle' not in s_lower):
        s = "Carte de séjour temporaire mention 'entrepreneur/profession libérale'"
    if ('carte de séjour' in s_lower
            and ('entrepreneur' in s_lower or 'profession libérale' in s_lower)
            and 'pluriannuelle' in s_lower):
        s = "Carte de séjour pluriannuelle mention 'entrepreneur/profession libérale'"
    if ('certificat de résidence' in s_lower
            and ('10 ans' in s_lower or 'dix ans' in s_lower)):
        s = 'Certificat de résidence de 10 ans'
    elif 'certificat de résidence' in s_lower:
        s = "Certificat de résidence d'un an"
    if ('carte de résident' in s_lower
            and ('10 ans' in s_lower or 'dix ans' in s_lower)
            and 'ue' not in s_lower.split() and 'permanent' not in s_lower):
        s = 'Carte de résident de 10 ans'
    if 'carte de résident' in s_lower and 'ue' in s_lower.split():
        s = 'Carte de résident de longue durée-UE'
    if 'carte de résident' in s_lower and 'permanent' in s_lower:
        s = 'Carte de résident permanent'
    if has_renouvellement:
        s = re.sub(r'\s*\bRenouvellement\b\s*', ' ', s, flags=re.IGNORECASE).strip()
        s = 'Renouvellement ' + s
    return s


def build_structured_df(path: Path) -> pd.DataFrame:
    with open(path) as f:
        cas = json.load(f)

    features = cas["%FEATURE_STRUCTURES"]
    sofa = next(fs for fs in features if fs.get("%TYPE") == "uima.cas.Sofa")
    text = sofa["sofaString"]

    document = path.parent.name
    annotator = path.stem

    custom_anns = [fs for fs in features if fs.get("%TYPE") in CUSTOM_TYPES]

    def find_ann(begin, end):
        for fs in custom_anns:
            if fs.get("begin", 0) < end and fs.get("end", 0) > begin:
                return fs
        return None

    def parse_comment_items(raw):
        return [c.lstrip("# ").strip() for c in raw.split("\n") if c.strip()]

    line_offsets = []
    pos = 0
    for line in text.split("\n"):
        line_offsets.append((pos, pos + len(line), line))
        pos += len(line) + 1

    section = None
    llm_recommendation = None
    annotated_recommendation = None
    llm_documents = []
    llm_legal_basis = []
    missing_documents = []
    missing_legal = []

    for lb, le, line in line_offsets:
        stripped = line.strip()

        if stripped == "# General recommendation:":
            section = "general"
            continue

        if stripped == "## Required documents:":
            section = "documents"
            ann = find_ann(lb, le)
            if ann:
                missing_documents = [
                    {"text": t, "status": "missing"}
                    for t in parse_comment_items(ann.get("Commentary") or "")
                ]
            continue

        if stripped == "## Legal basis:":
            section = "legal"
            ann = find_ann(lb, le)
            if ann:
                missing_legal = [
                    {"source": s, "article_code": c, "status": "missing"}
                    for s, c in (
                        _parse_legal_ref(t)
                        for t in parse_comment_items(ann.get("Sourcecommentary") or "")
                    )
                ]
            continue

        if stripped.startswith("## "):
            section = None
            continue

        if section == "general" and stripped:
            llm_recommendation = stripped
            ann = find_ann(lb, le)
            if ann:
                raw = ann.get("Commentary") or ""
                annotated_recommendation = raw.lstrip("# ").strip() or llm_recommendation
            else:
                annotated_recommendation = llm_recommendation
            section = None

        elif section == "documents" and stripped.startswith("-"):
            ann = find_ann(lb, le)
            status = ann.get("Validdocument", "incorrect") if ann else "correct"
            llm_documents.append({"text": stripped.removeprefix("- "), "status": status})

        elif section == "legal" and stripped.startswith("-"):
            ann = find_ann(lb, le)
            status = ann.get("Invalidsource", "incorrect") if ann else "correct"
            source, article_code = _parse_legal_ref(stripped.removeprefix("- "))
            llm_legal_basis.append({"source": source, "article_code": article_code, "status": status})

    def _norm_doc(entry):
        has_passeport = bool(re.search(r'\bpasseport\b', entry, re.IGNORECASE))
        has_vls = bool(re.search(r'vls[-\s]?ts|visa\s+(?:de\s+)?long\s+s[eé]jour', entry, re.IGNORECASE))
        if has_passeport and has_vls:
            return ["Passeport valide", "VLS-TS"]
        if has_passeport:
            return ["Passeport valide"]
        if has_vls:
            return ["VLS-TS"]
        if re.search(r'photos?\s+d\'identit[eé]|e-photo', entry, re.IGNORECASE):
            return ["3 photos d'identité récentes ou e-photo"]
        if (re.search(r'autorisation\s+de\s+travail', entry, re.IGNORECASE)
                and re.search(r'employeur', entry, re.IGNORECASE)):
            return ["Autorisation de travail délivrée par l'employeur"]
        if (re.search(r'justificatif', entry, re.IGNORECASE)
                and re.search(r'adresse', entry, re.IGNORECASE)):
            return ["Justificatif de domicile de moins de 6 mois"]
        if re.search(r'justificatif\s+de\s+domicile', entry, re.IGNORECASE):
            if re.search(r'6\s*mois|six\s+mois', entry, re.IGNORECASE):
                return ["Justificatif de domicile de moins de 6 mois"]
            if re.search(r'3\s*mois|trois\s+mois', entry, re.IGNORECASE):
                return ["Justificatif de domicile de moins de 3 mois"]
            if not re.search(r'\d+\s*mois', entry, re.IGNORECASE):
                return ["Justificatif de domicile de moins de 6 mois"]
        if (re.search(r'bulletin\s+de\s+paie|fiche\s+de\s+paie|bulletin\s+de\s+salaire', entry, re.IGNORECASE)
                or (re.search(r'justificatif', entry, re.IGNORECASE)
                    and re.search(r'ressources?|r[eé]mun[eé]ration', entry, re.IGNORECASE))):
            return ["Justificatif de ressources"]
        if re.search(r'contrat\s+de\s+travail', entry, re.IGNORECASE):
            return ["Contrat de travail ou promesse d'embauche"]
        if (re.search(r'm[eé]dical', entry, re.IGNORECASE)
                and re.search(r'OFII', entry, re.IGNORECASE)):
            return ["Certificat médical délivré par l'OFII"]
        if re.search(r'(?:acte|certificat)\s+de\s+mariage', entry, re.IGNORECASE):
            return ["Acte de mariage"]
        if (re.search(r'justificatif', entry, re.IGNORECASE)
                and re.search(r'communaut[eé]\s+de\s+vie', entry, re.IGNORECASE)):
            return ["Justificatif de communauté de vie"]
        if re.search(r'vie\s+commune', entry, re.IGNORECASE):
            return ["Justificatif de vie commune"]
        if (re.search(r'justificatif', entry, re.IGNORECASE)
                and re.search(r'conjoint', entry, re.IGNORECASE)
                and re.search(r'fran[cç]ais', entry, re.IGNORECASE)):
            return ["Justificatif de nationalité française du conjoint"]
        if (re.search(r'carte\s+de\s+s[eé]jour|titre\s+de\s+s[eé]jour', entry, re.IGNORECASE)
                and not re.search(r'formulaire', entry, re.IGNORECASE)):
            return ["Titre de séjour en cours de validité"]
        return [entry]

    _NO_DOCS_PHRASES = ("Aucune carte de séjour", "Aucun titre de séjour", "Rien à faire", "Pas de titre de séjour nécessaire")

    all_documents = llm_documents + missing_documents
    all_legal = llm_legal_basis + missing_legal
    normed_rec = _norm_rec(annotated_recommendation)
    no_docs = normed_rec is not None and any(p in normed_rec for p in _NO_DOCS_PHRASES)
    return pd.DataFrame([{
        "document": document,
        "annotator": annotator,
        "llm_recommendation": llm_recommendation,
        "annotated_recommendation": normed_rec,
        "required_documents": [] if no_docs else [
            normed
            for d in all_documents if d["status"] == "correct"
            for normed in _norm_doc(d["text"])
        ],
        "legal_basis": [
            {**e, "article_code": (e["article_code"] or "").replace(".", "")}
            for e in all_legal if e["status"] == "correct"
        ],
    }])


def load_annotator_dfs(annotation_dir: Path) -> dict[str, pd.DataFrame]:
    ann_files = sorted(
        p for p in annotation_dir.glob("*/*.json")
        if p.stem != "INITIAL_CAS"
    )
    by_annotator = defaultdict(list)
    for p in ann_files:
        by_annotator[p.stem].append(p)

    annotator_dfs = {}
    for annotator, files in sorted(by_annotator.items()):
        annotator_dfs[annotator] = pd.concat(
            [build_structured_df(f) for f in files],
            ignore_index=True,
        )
    return annotator_dfs


def _kappa(y1, y2):
    if len(y1) < 2 or len(set(y1) | set(y2)) < 2:
        return np.nan
    try:
        return cohen_kappa_score(y1, y2)
    except Exception:
        return np.nan


def pairwise_kappa(annotators, get_labels):
    mat = pd.DataFrame(np.nan, index=annotators, columns=annotators)
    for a in annotators:
        mat.loc[a, a] = 1.0
    for a1, a2 in combinations(annotators, 2):
        y1, y2 = get_labels(a1, a2)
        k = _kappa(y1, y2)
        mat.loc[a1, a2] = mat.loc[a2, a1] = k
    return mat.astype(float)


def common_rows(dfs, a1, a2):
    df1, df2 = dfs[a1], dfs[a2]
    docs = sorted(set(df1["document"]) & set(df2["document"]))
    get = lambda df, doc: df[df["document"] == doc].iloc[0]
    return [(get(df1, d), get(df2, d)) for d in docs]


def rec_labels(dfs, a1, a2):
    pairs = common_rows(dfs, a1, a2)
    return (
        [r1["annotated_recommendation"] for r1, _ in pairs],
        [r2["annotated_recommendation"] for _, r2 in pairs],
    )


def doc_labels(dfs, a1, a2):
    y1, y2 = [], []
    for r1, r2 in common_rows(dfs, a1, a2):
        s1 = set(r1["required_documents"])
        s2 = set(r2["required_documents"])
        for item in s1 | s2:
            y1.append("correct" if item in s1 else "incorrect")
            y2.append("correct" if item in s2 else "incorrect")
    return y1, y2


def _norm_code(code):
    return re.sub(r'[\s.]', '', code or '').upper()


def _legal_key(e):
    src, code = e["source"], e["article_code"]
    if src is None or code is None:
        return None
    return (src, _norm_code(code))


def legal_labels(dfs, a1, a2):
    y1, y2 = [], []
    for r1, r2 in common_rows(dfs, a1, a2):
        k1 = {k for e in r1["legal_basis"] if (k := _legal_key(e)) is not None}
        k2 = {k for e in r2["legal_basis"] if (k := _legal_key(e)) is not None}
        for item in k1 | k2:
            y1.append("correct" if item in k1 else "incorrect")
            y2.append("correct" if item in k2 else "incorrect")
    return y1, y2


def _set_f1(s1, s2):
    """Dice coefficient (symmetric F1) for two sets."""
    if not s1 and not s2:
        return 1.0
    denom = len(s1) + len(s2)
    return 2 * len(s1 & s2) / denom


def _doc_set(row):
    return set(row["required_documents"])


def _legal_set(row):
    return {k for e in row["legal_basis"] if (k := _legal_key(e)) is not None}


def pairwise_f1(annotators, get_rows_fn, get_sets):
    mat = pd.DataFrame(np.nan, index=annotators, columns=annotators)
    for a in annotators:
        mat.loc[a, a] = 1.0
    for a1, a2 in combinations(annotators, 2):
        scores = [_set_f1(get_sets(r1), get_sets(r2)) for r1, r2 in get_rows_fn(a1, a2)]
        mat.loc[a1, a2] = mat.loc[a2, a1] = np.mean(scores) if scores else np.nan
    return mat.astype(float)


STANDARD_ANNOTATORS = {
    "A1": "aabtout",
    "A2": "jdelau01",
    "A3": "kmoussaoui",
    "A4": "tschuller",
    "A5": "ewikszak",
    "A6": "plallement",
}


def _compute_and_plot(dfs, annotator_list, label):
    get_rows = lambda a1, a2: common_rows(dfs, a1, a2)

    kappa_rec   = pairwise_kappa(annotator_list, lambda a1, a2: rec_labels(dfs, a1, a2))
    kappa_docs  = pairwise_kappa(annotator_list, lambda a1, a2: doc_labels(dfs, a1, a2))
    kappa_legal = pairwise_kappa(annotator_list, lambda a1, a2: legal_labels(dfs, a1, a2))
    f1_docs     = pairwise_f1(annotator_list, get_rows, _doc_set)
    f1_legal    = pairwise_f1(annotator_list, get_rows, _legal_set)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for ax, mat, title in zip(axes[0],
            [kappa_rec, kappa_docs, kappa_legal],
            ["General recommendation", "Required documents", "Legal basis"]):
        sns.heatmap(mat, annot=True, fmt=".2f", vmin=-1, vmax=1,
                    cmap="RdYlGn", linewidths=0.5, ax=ax)
        ax.set_title(f"Cohen's κ — {title} ({label})")
    axes[1, 0].axis("off")
    for ax, mat, title in zip(axes[1, 1:],
            [f1_docs, f1_legal],
            ["Required documents", "Legal basis"]):
        sns.heatmap(mat, annot=True, fmt=".2f", vmin=0, vmax=1,
                    cmap="RdYlGn", linewidths=0.5, ax=ax)
        ax.set_title(f"F1 — {title} ({label})")
    plt.tight_layout()
    plt.show()

    print(f"\n=== {label} ===")
    print("\n— Cohen's κ: General recommendation —")
    print(kappa_rec.round(3).to_string())
    print("\n— Cohen's κ: Required documents —")
    print(kappa_docs.round(3).to_string())
    print("\n— Cohen's κ: Legal basis —")
    print(kappa_legal.round(3).to_string())
    print("\n— F1: Required documents —")
    print(f1_docs.round(3).to_string())
    print("\n— F1: Legal basis —")
    print(f1_legal.round(3).to_string())

    return kappa_rec, kappa_docs, kappa_legal, f1_docs, f1_legal


def compute_iaa(expert_dfs: dict[str, pd.DataFrame]):
    annotators = sorted(a for a, df in expert_dfs.items() if len(df) >= 2)
    return _compute_and_plot(expert_dfs, annotators, "expert general")


def compute_iaa_standard(annotator_dfs: dict[str, pd.DataFrame],
                         standard_annotators: dict[str, str] = STANDARD_ANNOTATORS):
    standard_dfs = {
        label: annotator_dfs[name][
            annotator_dfs[name]["document"].str.contains("standard", case=False, na=False)
        ].reset_index(drop=True)
        for label, name in standard_annotators.items()
        if name in annotator_dfs
    }
    return _compute_and_plot(standard_dfs, list(standard_dfs), "standard")


if __name__ == "__main__":
    annotator_dfs = load_annotator_dfs(ANNOTATION_DIR)
    for name, df in annotator_dfs.items():
        print(f"{name}: {len(df)} documents")

    expert_dfs = {
        annotator: df[df["document"].str.startswith("expert_general")].reset_index(drop=True)
        for annotator, df in annotator_dfs.items()
    }

    compute_iaa(expert_dfs)
    compute_iaa_standard(annotator_dfs)
