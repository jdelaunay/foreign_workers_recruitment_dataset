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
from sentence_transformers import SentenceTransformer



ANNOTATION_DIR = Path("data/project-admin-2026-06-05-132023/annotation")

CUSTOM_TYPES = {
    "webanno.custom.Documentannotation",
    "webanno.custom.Generalannotation",
    "webanno.custom.Tokenlevel",
}

VLS_TS_VARIANTS = [
    "vls-ts",
    "vls t s",
    "visa vls ts",
    "vls-ts mention talent",
    "vls-ts mention salarié",
    "visa de long séjour",
    "visa de long séjour valide",
    "visa de long séjour valant titre de séjour (vls-ts) si applicable",
    "visa de long séjour valant titre de séjour",
    "visa de long séjour se terminant (vls-ts)",
    "visa de long séjour ou titre de séjour en cours de validité",
    "titre de séjour actuel (vls-ts travailleur salarié)",
    "titre de séjour actuel (vls-ts stagiaire)",
    "visa de long séjour valant titre de séjour (vls-ts) ou visa de travail",
    "titre de séjour en cours de validité (ou visa de long séjour si première demande)",
    "visa de long séjour pour entrée en france (à obtenir au consulat de france en turquie)",
]

VLS_T_VARIANTS = [
    "vls-t",
    "vls t",
    "visa de long séjour temporaire",
    "visa de long séjour temporaire ou titre de séjour en cours de validité",
    "visa long séjour temporaire",
]

VISA_COURT_SEJOUR_VARIANTS = [
    "visa court séjour",
    "visa de court séjour",
    "visa de court séjour ou titre de séjour en cours de validité",
    "visa court séjour ou titre de séjour en cours de validité",
]
NO_PERMIT_VARIANTS = ("Aucune carte de séjour", "Aucun titre de séjour", "Rien à faire", "Pas de titre de séjour nécessaire")



_FRANCO_COUNTRIES = [
    (r'alg[eé]rien|alg[eé]rie\b',                   'franco-algérien'),
    (r'marocain|maroc\b',                             'franco-marocain'),
    (r'tunisien|tunisie\b',                           'franco-tunisien'),
    (r'burkinab[eè]|burkina\b',                      'franco-burkinabè'),
    (r'ivoirien|c[oô]te.d.ivoire',                   'franco-ivoirien'),
    (r'mauritanien|mauritanie\b',                     'franco-mauritanien'),
    (r'gabonais|gabon\b',                             'franco-gabonais'),
    (r'b[eé]ninois|b[eé]nin\b',                      'franco-béninois'),
    (r'congolais|congo\b',                            'franco-congolais'),
    (r'camerounais|cameroun\b',                       'franco-camerounais'),
    (r'nig[eé]rien|niger\b',                         'franco-nigérien'),
    (r'malien|mali\b',                                'franco-malien'),
    (r'centrafricain|centrafrique\b',                 'franco-centrafricain'),
    (r's[eé]n[eé]galais|s[eé]n[eé]gal\b',           'franco-sénégalais'),
    (r'togolais|togo\b',                              'franco-togolais'),
    (r'japonais|japon\b',                             'franco-japonais'),
    (r'n[eé]o.z[eé]landais|nouvelle.z[eé]lande',    'franco-néo-zélandais'),
    (r'canadien|canada\b',                            'franco-canadien'),
    (r'australien|australie\b',                       'franco-australien'),
    (r'sud.cor[eé]en|cor[eé]e.du.sud',               'franco-sud-coréen'),
    (r'russe|russie\b',                               'franco-russe'),
    (r'argentin|argentine\b',                         'franco-argentin'),
    (r'hongkongais|hong.kong',                        'franco-hongkongais'),
    (r'chilien|chili\b',                              'franco-chilien'),
    (r'colombien|colombie\b',                         'franco-colombien'),
    (r'uruguayen|uruguay\b',                          'franco-uruguayen'),
    (r'mexicain|mexique\b',                           'franco-mexicain'),
    (r'ta[iï]wanais|ta[iï]wan\b',                   'franco-taïwanais'),
    (r'br[eé]silien|br[eé]sil\b',                   'franco-brésilien'),
    (r'p[eé]ruvien|p[eé]rou\b',                     'franco-péruvien'),
    (r'[eé]quatorien|[eé]quateur\b',                 'franco-équatorien'),
]


def _normalize_bilateral(text):
    """Return 'Accord franco-X' if text contains 'franco'/'france' + a known country name or adjective."""
    if not re.search(r'franco|france', text, re.IGNORECASE):
        return None
    for pattern, canonical in _FRANCO_COUNTRIES:
        if re.search(pattern, text, re.IGNORECASE):
            return f'Accord {canonical}'
    return None


def _infer_source(code):
    """Infer source from a bare article code when no explicit source is present.

    CESEDA uses 3-digit article numbers (L233, R311, D532…).
    Code du Travail uses 4-digit article numbers (L1237, R5221, D5221…).
    """
    m = re.match(r'^[A-Z]D?(\d+)', code, re.IGNORECASE)
    if not m:
        return None
    return 'Code du Travail' if len(m.group(1)) >= 4 else 'CESEDA'


def _parse_legal_ref(text):
    """Return (source, article_code) from a legal basis line."""
    clean = re.sub(r'\s*\[.*?\](\s*\(Similarité\s*:[^)]*\))?', '', text).strip()
    # Strip trailing parenthetical descriptions: "R5221-20 (conditions de...)" → "R5221-20"
    clean = re.sub(r'\s*\([^)]*\)\s*$', '', clean).strip()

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
        return 'Accord Bilatéral', _normalize_bilateral(clean) or decree

    m = re.match(r'^(Directive\s+\S+)', clean, re.IGNORECASE)
    if m:
        return 'Directive', m.group(1)

    for prefix in ('Arrêté', 'Décret'):
        if clean.startswith(prefix):
            normalized = _normalize_bilateral(clean)
            if normalized:
                return 'Accord Bilatéral', normalized
            decree = re.split(r'\s+[-–:|]\s+', clean, maxsplit=1)[0].strip()
            return prefix, decree

    m = re.match(r'^(Annexe\s+\S+)', clean)
    if m:
        return 'CESEDA', m.group(1)

    m = re.match(
        r'^([A-Z][A-Z0-9.\-]+(?:\s+[A-Z][A-Z0-9.\-]+)*)\s+'
        r'(CESEDA|Code du [Tt]ravail|Service-?Public)\s*(?:[-–]\s+|$)',
        clean
    )
    if m:
        code_part, source_raw = m.group(1).strip(), m.group(2).strip().lower()
        if 'ceseda' in source_raw:
            source = 'CESEDA'
        elif 'travail' in source_raw:
            source = 'Code du Travail'
        else:
            source = 'Service-Public'
        return source, code_part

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
                return source, _normalize_bilateral(code_part) or code_part
            elif 'directive' in source_raw:
                source = 'Directive'
            else:
                source = None
            return source, code_part

    # Bare article code with no explicit source — infer from number length
    if re.match(r'^[A-Z]D?\d{3,}', clean, re.IGNORECASE):
        return _infer_source(clean), clean

    return None, clean


def _norm_rec(s):
    if s is None:
        return s
    s = re.sub(r'\s*##.*', '', s).strip()
    s = re.sub(r'\bPasseport talent\b', 'Carte de séjour pluriannuelle talent', s, flags=re.IGNORECASE)
    s = re.sub(r'\s*-\s*', '-', s)
    s_lower = s.lower()
    normed_s = ''
    has_renouvellement = bool(re.search(r'\brenouvellement\b', s_lower))
    has_vls_ts = bool(re.search(r'vls[-\s]?ts|visa\s+(?:de\s+)?long\s+s[eé]jour', s_lower, re.IGNORECASE))
    has_vls_t = bool(re.search(r'vls[-\s]?t\b', s_lower, re.IGNORECASE))
    has_visa_court = bool(re.search(r'visa\s+court\s+s[eé]jour\b', s_lower, re.IGNORECASE))
    if (any(phrase in s_lower for phrase in ["aucune", "aucun", "pas de"]) and any(phrase in s_lower for phrase in ["carte de séjour", "titre de séjour", "document de séjour", "démarche"])) or s_lower.strip() in NO_PERMIT_VARIANTS:
        return "Aucun titre de séjour nécessaire"
    if has_renouvellement:
        normed_s += 'Renouvellement '
    
    if 'carte de séjour' in s_lower: 
        if 'travailleur temporaire' in s_lower:
            normed_s += "Carte de séjour temporaire mention 'travailleur temporaire'"
        if 'salarié' in s_lower:
            if 'salarié qualifié' not in s_lower and 'pluriannuelle' not in s_lower:
                normed_s += "Carte de séjour temporaire mention 'salarié'"
            elif 'pluriannuelle' in s_lower and 'talent' not in s_lower and 'salarié qualifié' not in s_lower:
                normed_s += "Carte de séjour pluriannuelle mention 'salarié'"
            elif 'talent' in s_lower and 'salarié qualifié' in s_lower:
                normed_s += "Carte de séjour pluriannuelle talent mention 'salarié qualifié'"
        elif 'vie privée' in s_lower:
            if 'pluriannuelle' not in s_lower:
                normed_s += "Carte de séjour temporaire mention 'vie privée et familiale'"
            else:
                normed_s += "Carte de séjour pluriannuelle mention 'vie privée et familiale'"
        elif ('entrepreneur' in s_lower or 'profession libérale' in s_lower):
            if 'pluriannuelle' not in s_lower:
                normed_s += "Carte de séjour temporaire mention 'entrepreneur/profession libérale'"
            else:
                normed_s += "Carte de séjour pluriannuelle mention 'entrepreneur/profession libérale'"
        elif ('carte de séjour' in s_lower or 'citoyen' in s_lower) and 'ue/eee/suisse' in s_lower:
            normed_s += "Carte de séjour Citoyen UE/EEE/Suisse"
    elif 'certificat de résidence' in s_lower:
        if ('10 ans' in s_lower or 'dix ans' in s_lower):
            normed_s += 'Certificat de résidence de 10 ans'
        else:
            normed_s += "Certificat de résidence d'un an"
    elif ('carte de résident' in s_lower
            and ('10 ans' in s_lower or 'dix ans' in s_lower)
            and 'ue' not in s_lower.split() and 'permanent' not in s_lower):
        normed_s += 'Carte de résident de 10 ans'
    elif 'carte' in s_lower and 'résident' in s_lower and 'ue' in s_lower:
        normed_s += 'Carte de résident de longue durée-UE'
    elif 'carte de résident' in s_lower and 'permanent' in s_lower:
        normed_s += 'Carte de résident permanent'
    if normed_s == '':
        normed_s = normed_s[:-1].strip()
        if s_lower in VLS_TS_VARIANTS or s_lower in VLS_T_VARIANTS or s_lower in VISA_COURT_SEJOUR_VARIANTS:
            return normed_s
    if normed_s in['Renouvellement ', ""]:
        normed_s = s_lower.strip()
        print(f"Debug: No specific normalization applied for entry: '{s}', returning original.")
    return normed_s


def _norm_doc(entry: str) -> list[str]:
    """Normalize a document entry to a canonical list of document names.

    Unknown entries are returned with a '!' prefix.
    """
    entry = entry.rstrip('.').replace("’", "'").replace('\n', '').replace('​', '').strip()
    has_passeport = bool(
        re.search(r'\bpasseport\b', entry, re.IGNORECASE)
        and not re.search(r'\bpasseport\s+talent\b', entry, re.IGNORECASE)
        and not re.search(r'\benfant\b', entry, re.IGNORECASE)
        and not re.search(r'\bconjointe?\b', entry, re.IGNORECASE)
        and not re.search(r'\b[eé]poux\b', entry, re.IGNORECASE)
        and not re.search(r'\b[eé]pouse\b', entry, re.IGNORECASE)
    )
    has_vls_ts = bool(re.search(r'vls[-\s]?ts|visa\s+(?:de\s+)?long\s+s[eé]jour', entry, re.IGNORECASE))
    has_vls_t = bool(re.search(r'vls[-\s]?t\b', entry, re.IGNORECASE))
    has_visa_court = bool(re.search(r'visa\s+court\s+s[eé]jour\b', entry, re.IGNORECASE))
    if has_passeport:
        ans = ["Passeport valide"]
        if has_vls_ts:
            ans += ["VLS-TS"]
        elif has_vls_t:
            ans += ["VLS-T"]
        elif has_visa_court:
            ans += ["Visa court séjour"]
        return ans
    if entry.lower() in VLS_TS_VARIANTS:
        return ["VLS-TS"]
    if entry.lower() in VLS_T_VARIANTS:
        return ["VLS-T"]
    if entry.lower() in VISA_COURT_SEJOUR_VARIANTS:
        return ["Visa court séjour"]
    if re.search(r'formulaire', entry, re.IGNORECASE) and re.search(r'cerfa', entry, re.IGNORECASE):
        m = re.search(r'n[°o]\s*(\d+(?:[*#]\d+)?)', entry, re.IGNORECASE)
        return [f"Formulaire Cerfa n°{m.group(1)}"] if m else ["Formulaire Cerfa"]
    if re.search(r'langue\s+fran[cç]aise|connaissance.*fran[cç]ais|maîtrise\s+du\s+fran[cç]ais|niveau\s+de\s+fran[cç]ais|fran[cç]ais.*niveau|tcf|delf|dilf|dalf|cecrl', entry, re.IGNORECASE):
        level = re.search(r'\b([ABC][12])\b', entry, re.IGNORECASE)
        level_str = level.group(1).upper() if level else None
        if level_str:
            return [f"Attestation de connaissance de la langue française à un niveau {level_str}"]
        return ["Attestation de connaissance de la langue française"]
    if re.search(r'dipl[oô]me', entry, re.IGNORECASE):
        return ["Copie du plus haut diplôme obtenu"]
    if (re.search(r'photos?', entry, re.IGNORECASE)
            or re.search(r'photographies?\s', entry, re.IGNORECASE) and re.search(r'identit[eé]', entry, re.IGNORECASE)
            or re.search(r'e-photo', entry, re.IGNORECASE)):
        return ["3 photos d'identité récentes ou e-photo"]
    if re.search(r'autorisation\s+de\s+travail', entry, re.IGNORECASE):
        return ["Autorisation de travail délivrée par l'employeur"]
    if re.search(r'justificatifs?', entry, re.IGNORECASE) and re.search(r'adresse', entry, re.IGNORECASE):
        return ["Justificatif de domicile de moins de 6 mois"]
    if re.search(r'justificatifs?\s+de\s+domicile', entry, re.IGNORECASE):
        if re.search(r'6\s*mois|six\s+mois', entry, re.IGNORECASE) or not re.search(r'\d+\s*mois', entry, re.IGNORECASE):
            return ["Justificatif de domicile de moins de 6 mois"]
        if re.search(r'3\s*mois|trois\s+mois', entry, re.IGNORECASE):
            return ["Justificatif de domicile de moins de 3 mois"]
    if re.search(r'preuves?', entry, re.IGNORECASE) and re.search(r'r[eé]sidence\s+l[eé]gale', entry, re.IGNORECASE) and re.search(r'pays', entry, re.IGNORECASE):
        return ["Preuve de résidence légale dans le pays de résidence"]
    if re.search(r"attestation\s+d'accueil", entry, re.IGNORECASE):
        return ["Attestation d'accueil"]
    if re.search(r'bulletins?|fiches?|justificatifs?', entry, re.IGNORECASE) and re.search(r'paies?|salaires?|ressources\s+financi[eè]res|r[eé]mun[eé]ration', entry, re.IGNORECASE):
        return ["Justificatif de ressources"]
    if re.search(r'contrat\s+de\s+travail', entry, re.IGNORECASE):
        return ["Contrat de travail ou promesse d'embauche"]
    if re.search(r"attestations?\s+de\s+travail|attestations?\s+d'emploi", entry, re.IGNORECASE):
        return ["Attestation de travail"]
    if re.search(r'm[eé]dical', entry, re.IGNORECASE) and re.search(r'OFII', entry, re.IGNORECASE):
        return ["Certificat médical délivré par l'OFII"]
    if re.search(r'certificat\s', entry, re.IGNORECASE) and re.search(r'm[eé]dical', entry, re.IGNORECASE) and re.search(r'consulat|consulaire', entry, re.IGNORECASE):
        return ["Certificat médical délivré par le consulat"]
    if re.search(r'(?:acte|certificat)\s+de\s+mariage', entry, re.IGNORECASE):
        return ["Acte de mariage"]
    if re.search(r'justificatifs?', entry, re.IGNORECASE) and re.search(r'communaut[eé]\s+de\s+vie', entry, re.IGNORECASE):
        return ["Justificatif de communauté de vie"]
    if re.search(r'vie\s+commune', entry, re.IGNORECASE):
        return ["Justificatif de vie commune"]
    if re.search(r'justificatifs?|preuves?', entry, re.IGNORECASE) and re.search(r'nationalit[eé] fran[cç]aise', entry, re.IGNORECASE):
        if re.search(r'conjointe?|[eé]pouse|[eé]poux', entry, re.IGNORECASE):
            return ["Justificatif de nationalité française du conjoint"]
        if re.search(r'enfants?', entry, re.IGNORECASE):
            return ["Justificatif de nationalité française des enfants"]
    if re.search(r'justificatifs?', entry, re.IGNORECASE) and re.search(r'PACS', entry, re.IGNORECASE):
        return ["Justificatif de PACS"]
    if (re.search(r'attestations?', entry, re.IGNORECASE) or re.search(r'd[eé]clarations?', entry, re.IGNORECASE)) and re.search(r'non', entry, re.IGNORECASE) and re.search(r'polygamie', entry, re.IGNORECASE):
        return ["Attestation sur l'honneur de non-polygamie"]
    if re.search(r'actes?\s+de\s+naissances?', entry, re.IGNORECASE):
        if re.search(r'enfants?', entry, re.IGNORECASE):
            return ["Extrait d'acte de naissance des enfants"]
        elif not re.search(r'[eé]poux|[eé]pouse|conjointe?|parents?|p[eè]re|m[eè]re', entry, re.IGNORECASE):
            return ["Extrait d'acte de naissance"]
    if (re.search(r'carte\s+de\s+s[eé]jour|titre\s+de\s+s[eé]jour|certificat\s+de\s+r[eé]sidence|carte\s+de\s+résident', entry, re.IGNORECASE)
            and not re.search(r'formulaire', entry, re.IGNORECASE)):
        return ["Titre de séjour en cours de validité"]
    if (re.search(r'document\s+de\s+voyage', entry, re.IGNORECASE) and re.search(r'valide', entry, re.IGNORECASE)) or "un document de voyage, délivré depuis moins de 10 ans" in entry.lower():
        return ["Document de voyage valide"]
    if re.search(r"engagement à respecter les principes de la République", entry, re.IGNORECASE):
        return ["Exemplaire signé de l'engagement à respecter les principes de la République"]
    if re.search(r'Curriculum vitae|CV', entry, re.IGNORECASE):
        return ["Curriculum Vitae (CV)"]
    if re.search(r'justificatifs?\s+de\s+qualification', entry, re.IGNORECASE):
        return ["Justificatif de qualification"]
    if re.search(r'k-?bis', entry, re.IGNORECASE):
        return ["Extrait Kbis à jour"]
    if re.search(r'frais\s|taxes?\s|timbres|visa?', entry, re.IGNORECASE) and re.search(r'99|90', entry) and re.search(r'€|euros?', entry, re.IGNORECASE):
        return ["Taxe de 99€"]
    if re.search(r'timbre', entry, re.IGNORECASE):
        _amt_re = re.compile(r'(\d[\d\s]*(?:[.,]\d+)?)\s*(?:€|euros?)', re.IGNORECASE)
        amounts = [float(m.replace(' ', '').replace(',', '.')) for m in _amt_re.findall(entry)]
        if not amounts:
            if re.search(r'gratuit|non requis', entry, re.IGNORECASE):
                return ["Timbre fiscal (gratuit)"]
            return ["Timbre fiscal (montant à préciser)"]
        if len(amounts) == 1:
            total = amounts[0]
        else:
            first, rest_sum = amounts[0], sum(amounts[1:])
            total = first if abs(first - rest_sum) < 0.01 else sum(amounts)
        amt = int(total) if total == int(total) else total
        return [f"Timbre fiscal de {amt}€"]
    return ["!" + entry]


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
        return [c.lstrip("# ").strip() for c in raw.split("\n") if c.strip() and not c.strip().startswith("##")]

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
                filtered = " ".join(
                    line.lstrip("# ").strip()
                    for line in raw.split("\n")
                    if line.strip() and not line.strip().startswith("##")
                )
                annotated_recommendation = filtered or llm_recommendation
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


    all_documents = llm_documents + missing_documents
    all_legal = llm_legal_basis + missing_legal
    normed_rec = _norm_rec(annotated_recommendation)
    no_docs = normed_rec is not None and any(p in normed_rec for p in NO_PERMIT_VARIANTS)
    return pd.DataFrame([{
        "document": document,
        "annotator": annotator,
        "llm_recommendation": llm_recommendation,
        "annotated_recommendation": normed_rec,
        "required_documents": [] if no_docs else [
            normed
            for d in all_documents if d["status"] in ("correct", "missing")
            for normed in _norm_doc(d["text"])
        ],
        "legal_basis": list({
            (e["source"], (e["article_code"] or "").replace(".", "")):
            {**e, "article_code": (e["article_code"] or "").replace(".", "")}
            for e in all_legal if e["status"] == "correct"
        }.values()),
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


def weighted_avg_kappa(annotators, get_labels):
    """Weighted average of pairwise Cohen's κ, each pair weighted by its sample count."""
    total_weight, total = 0.0, 0.0
    for a1, a2 in combinations(annotators, 2):
        y1, y2 = get_labels(a1, a2)
        k = _kappa(y1, y2)
        n = len(y1)
        if np.isnan(k) or n == 0:
            continue
        total += k * n
        total_weight += n
    return total / total_weight if total_weight > 0 else np.nan


def common_rows(dfs, a1, a2):
    df1, df2 = dfs[a1], dfs[a2]
    docs = sorted(set(df1["document"]) & set(df2["document"]))
    get = lambda df, doc: df[df["document"] == doc].iloc[0]
    return [(get(df1, d), get(df2, d)) for d in docs]


def _base_rec(rec):
    """Normalise a recommendation for same-permit matching:
    strip any part before '+', then strip a leading 'Renouvellement ' prefix."""
    if rec is None:
        return rec
    if '+' in rec:
        rec = rec.split('+', 1)[1].strip()
    return rec.removeprefix("Renouvellement ")


def common_rows_same_rec(dfs, a1, a2):
    """Like common_rows but restricted to pairs where both annotators share the same base recommendation.

    When a recommendation contains '+', only the part after '+' is used for matching,
    so 'VLS-TS + X' and 'X' are treated as the same recommendation for document/legal comparison.
    """
    return [
        (r1, r2) for r1, r2 in common_rows(dfs, a1, a2)
        if _base_rec(r1["annotated_recommendation"]) is not None
        and _base_rec(r1["annotated_recommendation"]) == _base_rec(r2["annotated_recommendation"])
    ]


def rec_labels(dfs, a1, a2):
    pairs = common_rows(dfs, a1, a2)
    return (
        [r1["annotated_recommendation"] for r1, _ in pairs],
        [r2["annotated_recommendation"] for _, r2 in pairs],
    )


_UE_EEE_RE = re.compile(r'citoyen\s+ue', re.IGNORECASE)


def _merge_ue_no_permit(label):
    if label is not None and _UE_EEE_RE.search(label):
        return "Aucun titre de séjour nécessaire"
    return label


def rec_labels_merged(dfs, a1, a2):
    y1, y2 = rec_labels(dfs, a1, a2)
    return [_merge_ue_no_permit(l) for l in y1], [_merge_ue_no_permit(l) for l in y2]


def rec_discordances(dfs, annotator_list):
    rows = []
    for a1, a2 in combinations(annotator_list, 2):
        for r1, r2 in common_rows(dfs, a1, a2):
            v1 = r1["annotated_recommendation"]
            v2 = r2["annotated_recommendation"]
            if v1 != v2:
                rows.append({
                    "pair": f"{a1} / {a2}",
                    "document": r1["document"],
                    "rec_1": v1,
                    "rec_2": v2,
                })
    return pd.DataFrame(rows, columns=["pair", "document", "rec_1", "rec_2"])


def doc_discordances(dfs, annotator_list):
    rows = []
    for a1, a2 in combinations(annotator_list, 2):
        for r1, r2 in common_rows_same_rec(dfs, a1, a2):
            s1 = set(r1["required_documents"])
            s2 = set(r2["required_documents"])
            only1, only2 = s1 - s2, s2 - s1
            if only1 or only2:
                rows.append({
                    "pair": f"{a1} / {a2}",
                    "document": r1["document"],
                    "annotated_recommendation": r1["annotated_recommendation"],
                    "only_in_1": "; ".join(sorted(only1)),
                    "only_in_2": "; ".join(sorted(only2)),
                })
    return pd.DataFrame(rows, columns=["pair", "document", "annotated_recommendation", "only_in_1", "only_in_2"])


def legal_discordances(dfs, annotator_list):
    rows = []
    for a1, a2 in combinations(annotator_list, 2):
        for r1, r2 in common_rows_same_rec(dfs, a1, a2):
            k1 = {k: e for e in r1["legal_basis"] if (k := _legal_key(e)) is not None}
            k2 = {k: e for e in r2["legal_basis"] if (k := _legal_key(e)) is not None}
            only1 = [k1[k] for k in k1 if k not in k2]
            only2 = [k2[k] for k in k2 if k not in k1]
            if only1 or only2:
                fmt = lambda entries: "; ".join(
                    f"{e['source']}: {e['article_code']}" for e in entries
                )
                rows.append({
                    "pair": f"{a1} / {a2}",
                    "document": r1["document"],
                    "annotated_recommendation": r1["annotated_recommendation"],
                    "only_in_1": fmt(only1),
                    "only_in_2": fmt(only2),
                })
    return pd.DataFrame(rows, columns=["pair", "document", "annotated_recommendation", "only_in_1", "only_in_2"])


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


FRENCH2ENG = {
    "Aucun titre de séjour nécessaire": "NO_PERMIT",
    "Carte de séjour temporaire mention 'travailleur temporaire'": "TW",
    "Carte de séjour temporaire mention 'salarié'": "T_EMPLOYEE",
    "Carte de séjour pluriannuelle mention 'salarié'": "MY_EMPLOYEE",
    "Carte de séjour pluriannuelle talent mention 'salarié qualifié'": "TALENT",
    "Carte de séjour temporaire mention 'vie privée et familiale'": "T_PFL",
    "Carte de séjour temporaire pluriannuelle 'vie privée et familiale'": "MY_PFL",
    "Carte de séjour temporaire mention 'entrepreneur/profession libérale'": "T_ENTREPRENEUR",
    "Carte de séjour pluriannuelle mention 'entrepreneur/profession libérale'": "MY_ENTREPRENEUR",
    "Carte de séjour Citoyen UE/EEE/Suisse": "EU_CITIZEN",
    "Certificat de résidence de 10 ans": "ARC_10Y",
    "Certificat de résidence d'un an": "ARC_1Y",
    "Carte de résident de 10 ans": "RESIDENT_CARD",
    "Carte de résident de longue durée-UE": "RC_LONG_STAY_UE",
    "Carte de résident permanent": "RC_PERMANENT",
}


def _to_eng(v):
    if v is None:
        return "Other"
    base = v.removeprefix("Renouvellement ") if v.startswith("Renouvellement ") else v
    eng = FRENCH2ENG.get(base, "Other")
    return ("R_" + eng) if v.startswith("Renouvellement ") and eng != "Other" else eng


def permit_confusion_matrix(dfs, annotator_list):
    """Count-based confusion matrix across all annotator pairs for permit type recommendations.

    Symmetric: each (a1, a2) pair contributes (rec_a1, rec_a2) and (rec_a2, rec_a1).
    Values outside known normed types are bucketed as 'Autre'.
    """

    counts = defaultdict(int)
    for a1, a2 in combinations(annotator_list, 2):
        for r1, r2 in common_rows(dfs, a1, a2):
            v1 = _to_eng(r1["annotated_recommendation"])
            v2 = _to_eng(r2["annotated_recommendation"])
            counts[(v1, v2)] += 1
            counts[(v2, v1)] += 1
    labels = sorted({v for v1, v2 in counts for v in (v1, v2)}, key=lambda x: (x == "Other", x))
    mat = pd.DataFrame(0, index=labels, columns=labels)
    for (v1, v2), n in counts.items():
        mat.loc[v1, v2] = n
    return mat


def _compute_and_plot(dfs, annotator_list, label):
    get_rows_same_rec = lambda a1, a2: common_rows_same_rec(dfs, a1, a2)

    kappa_rec        = pairwise_kappa(annotator_list, lambda a1, a2: rec_labels(dfs, a1, a2))
    kappa_rec_merged = pairwise_kappa(annotator_list, lambda a1, a2: rec_labels_merged(dfs, a1, a2))
    f1_docs          = pairwise_f1(annotator_list, get_rows_same_rec, _doc_set)
    f1_legal         = pairwise_f1(annotator_list, get_rows_same_rec, _legal_set)
    conf_permit      = permit_confusion_matrix(dfs, annotator_list)

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    slug = label.replace(" ", "_")

    matrices = [
        (kappa_rec,        f"Cohen's κ — General recommendation ({label})",                        f"kappa_rec_{slug}",        -1, 1),
        (kappa_rec_merged, f"Cohen's κ — General recommendation, UE=Aucun ({label})",              f"kappa_rec_merged_{slug}", -1, 1),
        (f1_docs,          f"F1 — Required documents ({label})",                                   f"f1_docs_{slug}",           0, 1),
        (f1_legal,         f"F1 — Legal basis ({label})",                                          f"f1_legal_{slug}",          0, 1),
    ]

    for mat, title, fname, vmin, vmax in matrices:
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(mat, annot=True, fmt=".2f", vmin=vmin, vmax=vmax,
                    cmap="RdYlGn", linewidths=0.5, ax=ax)
        ax.set_title(title)
        fig.tight_layout()
        out = results_dir / f"{fname}.png"
        fig.savefig(out, dpi=150)
        plt.show()

    if not conf_permit.empty:
        n = len(conf_permit)
        fig, ax = plt.subplots(figsize=(max(7, n), max(6, n - 1)))
        sns.heatmap(conf_permit, annot=True, fmt="d", cmap="Blues",
                    linewidths=0.5, ax=ax)
        ax.set_title(f"Permit type confusion — counts ({label})")
        ax.set_xlabel("Annotator 2"); ax.set_ylabel("Annotator 1")
        fig.tight_layout()
        out = results_dir / f"confusion_permit_{slug}.png"
        fig.savefig(out, dpi=150)
        plt.show()
        print(f"Saved: {out}")
        csv_out = results_dir / f"confusion_permit_{slug}.csv"
        conf_permit.to_csv(csv_out)
        print(f"Saved: {csv_out}")
        print(f"Saved: {out}")

    avg_kappa_rec        = weighted_avg_kappa(annotator_list, lambda a1, a2: rec_labels(dfs, a1, a2))
    avg_kappa_rec_merged = weighted_avg_kappa(annotator_list, lambda a1, a2: rec_labels_merged(dfs, a1, a2))

    print(f"\n=== {label} ===")
    print("\n— Cohen's κ: General recommendation —")
    print(kappa_rec.round(3).to_string())
    print(f"  → Weighted average κ: {avg_kappa_rec:.3f}")
    print("\n— Cohen's κ: General recommendation (UE/EEE/Suisse → Aucun titre de séjour nécessaire) —")
    print(kappa_rec_merged.round(3).to_string())
    print(f"  → Weighted average κ: {avg_kappa_rec_merged:.3f}")
    print("\n— F1: Required documents —")
    print(f1_docs.round(3).to_string())
    print("\n— F1: Legal basis —")
    print(f1_legal.round(3).to_string())

    disc       = rec_discordances(dfs, annotator_list)
    disc_docs  = doc_discordances(dfs, annotator_list)
    disc_legal = legal_discordances(dfs, annotator_list)

    for title, df, fname in [
        ("annotated recommendation", disc,       f"discordances_rec_{slug}.csv"),
        ("required documents",       disc_docs,  f"discordances_docs_{slug}.csv"),
        ("legal basis",              disc_legal, f"discordances_legal_{slug}.csv"),
    ]:
        print(f"\n— Pairwise discordances: {title} —")
        if df.empty:
            print("(none)")
        else:
            with pd.option_context("display.max_colwidth", None, "display.max_rows", None):
                print(df.to_string(index=False))
            path = results_dir / fname
            df.to_csv(path, index=False)
            print(f"Saved: {path}")

    return kappa_rec, kappa_rec_merged, f1_docs, f1_legal


def compute_iaa(expert_dfs: dict[str, pd.DataFrame]):
    name_to_label = {v: k for k, v in STANDARD_ANNOTATORS.items()}
    labeled_dfs = {
        name_to_label.get(name, name): df
        for name, df in expert_dfs.items()
    }
    annotators = sorted(a for a, df in labeled_dfs.items() if len(df) >= 2)
    return _compute_and_plot(labeled_dfs, annotators, "expert general")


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


def _collect_doc_pairs(ann_files) -> pd.DataFrame:
    """Collect (original, normed) pairs for all recognized document entries."""
    rows = []
    for path in ann_files:
        with open(path) as f:
            cas = json.load(f)
        features = cas["%FEATURE_STRUCTURES"]
        sofa = next(fs for fs in features if fs.get("%TYPE") == "uima.cas.Sofa")
        text = sofa["sofaString"]
        document, annotator = path.parent.name, path.stem

        custom_anns = [fs for fs in features if fs.get("%TYPE") in CUSTOM_TYPES]

        def find_ann(b, e):
            return next((fs for fs in custom_anns if fs.get("begin", 0) < e and fs.get("end", 0) > b), None)

        def parse_items(raw):
            return [c.lstrip("# ").strip() for c in raw.split("\n") if c.strip() and not c.strip().startswith("##")]

        line_offsets, pos = [], 0
        for line in text.split("\n"):
            line_offsets.append((pos, pos + len(line), line))
            pos += len(line) + 1

        section = None
        for lb, le, line in line_offsets:
            stripped = line.strip()
            if stripped == "## Required documents:":
                section = "documents"
                ann = find_ann(lb, le)
                if ann:
                    for t in parse_items(ann.get("Commentary") or ""):
                        for normed in _norm_doc(t):
                            if not normed.startswith("!"):
                                rows.append({"document": document, "annotator": annotator,
                                             "original": t, "normed": normed})
                continue
            if stripped.startswith("## "):
                section = None
                continue
            if section == "documents" and stripped.startswith("-"):
                orig = stripped.removeprefix("- ")
                for normed in _norm_doc(orig):
                    if not normed.startswith("!"):
                        rows.append({"document": document, "annotator": annotator,
                                     "original": orig, "normed": normed})
    return pd.DataFrame(rows)


def compute_embedding_similarities(annotator_dfs: dict[str, pd.DataFrame],
                                   ann_files) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute cosine similarities between original and normalized doc/rec text.

    Returns (doc_pairs_df, rec_pairs_df) with a 'similarity' column each.
    """

    doc_pairs_df = _collect_doc_pairs(ann_files)

    rec_pairs_rows = [
        {"annotator": name, "document": row["document"],
         "original": row["llm_recommendation"], "normed": row["annotated_recommendation"]}
        for name, df in annotator_dfs.items()
        for _, row in df.iterrows()
        if row["llm_recommendation"] and row["annotated_recommendation"]
    ]
    rec_pairs_df = pd.DataFrame(rec_pairs_rows)

    print(f"Document norm pairs  : {len(doc_pairs_df)}")
    print(f"Recommendation pairs : {len(rec_pairs_df)}")

    print("\nLoading BAAI/bge-m3...")
    model = SentenceTransformer("BAAI/bge-m3")

    all_unique_texts = list(
        set(doc_pairs_df["original"]) | set(doc_pairs_df["normed"])
        | set(rec_pairs_df["original"]) | set(rec_pairs_df["normed"])
    )
    print(f"Encoding {len(all_unique_texts)} unique texts...")
    embs = model.encode(all_unique_texts, show_progress_bar=True, batch_size=32)
    t2e = {t: e for t, e in zip(all_unique_texts, embs)}

    def _cosine_sim(a, b):
        a, b = np.array(a, dtype=float), np.array(b, dtype=float)
        d = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / d) if d > 0 else 0.0

    doc_pairs_df["similarity"] = doc_pairs_df.apply(
        lambda r: _cosine_sim(t2e[r["original"]], t2e[r["normed"]]), axis=1)
    rec_pairs_df["similarity"] = rec_pairs_df.apply(
        lambda r: _cosine_sim(t2e[r["original"]], t2e[r["normed"]]), axis=1)

    def _agg(df):
        return (df.groupby("normed")["similarity"]
                .agg(n="count", avg_similarity="mean", std="std")
                .sort_values("avg_similarity", ascending=False)
                .round(4))

    print(f"\nOverall avg similarity — documents      : {doc_pairs_df['similarity'].mean():.4f}")
    print(f"Overall avg similarity — recommendations: {rec_pairs_df['similarity'].mean():.4f}")
    print("\n— Avg similarity per normed document entry —")
    print(_agg(doc_pairs_df).to_string())
    print("\n— Avg similarity per normed recommendation —")
    print(_agg(rec_pairs_df).to_string())

    return doc_pairs_df, rec_pairs_df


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

    a1_name = STANDARD_ANNOTATORS["A1"]
    a2_name = STANDARD_ANNOTATORS["A2"]
    if a1_name in annotator_dfs and a2_name in annotator_dfs:
        print("\n=== Normed legal basis — A1 / A2 ===")
        for r1, r2 in common_rows(annotator_dfs, a1_name, a2_name):
            s1 = sorted(_legal_set(r1))
            s2 = sorted(_legal_set(r2))
            print(f"\n{r1['document']}")
            print(f"  Rec: {r1['annotated_recommendation'], r2['annotated_recommendation']}")
            print(f"  A1: {s1}")
            print(f"  A2: {s2}")

    print("\n=== Extra legal basis annotated by A1 vs each other annotator (same permit type) ===")
    for label, name in sorted(STANDARD_ANNOTATORS.items()):
        if label == "A1" or name not in annotator_dfs:
            continue
        pairs = common_rows_same_rec(annotator_dfs, a1_name, name)
        if not pairs:
            print(f"  A1 vs {label} ({name}): no common profiles with same permit type")
            continue
        diffs = [len(r1["legal_basis"]) - len(r2["legal_basis"]) for r1, r2 in pairs]
        print(f"  A1 vs {label} ({name}): n={len(diffs)}, avg extra A1 legal = {sum(diffs)/len(diffs):+.2f}"
              f"  (A1 avg={sum(len(r1['legal_basis']) for r1, _ in pairs)/len(pairs):.1f},"
              f" {label} avg={sum(len(r2['legal_basis']) for _, r2 in pairs)/len(pairs):.1f})")

    ann_files = sorted(
        p for p in ANNOTATION_DIR.glob("*/*.json")
        if p.stem != "INITIAL_CAS"
    )
    compute_embedding_similarities(annotator_dfs, ann_files)
