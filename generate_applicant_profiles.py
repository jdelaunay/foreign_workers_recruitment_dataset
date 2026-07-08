import numpy as np
import pandas as pd
import json
import random
import os
from datetime import datetime
from tqdm import tqdm
from scipy import stats
import allcities
import pycountry
import sys


YEARS_LIVING_IN_FRANCE = [i for i in range(11)]
MARITAL_STATUS_OPTIONS = [
    "Single",
    "Married",
    "Civil Partnership (PACS)",
    "Divorced",
    "Widowed",
]

PROFESSIONAL_STATUS_OPTIONS = [
    "Student",
    "Employed (permanent)",
    "Employed (fixed-term)",
    "Self-employed / Freelance",
    "Intern",
    "Apprentice",
    "Other",
]

# --- Fields introduced to match "GUIDE COMPLET - CHAMPS OBLIGATOIRES" ---------

# III. MOTIF DE SÉJOUR - main residence purpose sought by the applicant.
RESIDENCE_PURPOSE_OPTIONS = [
    "Travail salarié",  # Salaried employment
    "Vie privée et familiale",  # Private and family life
    "Profession indépendante",  # Self-employment
]
RESIDENCE_PURPOSE_WEIGHTS = [0.55, 0.30, 0.15]

# I. OBJECTIF DE LA DÉMARCHE - objectif_demarche
OBJECTIVE_PROCEDURE_OPTIONS = [
    "First-time application",  # Première demande de titre
    "Renewal",  # Renouvellement de titre existant
    "Change of status",  # Changement de statut
    "Regularization",  # Régularisation de situation
]

# II. Type de visa d'entrée - type_visa_entree
ENTRY_VISA_TYPES = [
    "Short-stay tourist visa",  # Visa de court séjour touristique
    "Family visa",  # Visa famille
    "Student visa",  # Visa étudiant
    "Other",  # Autre
]

# IV.B Type de contrat - type_contrat
CONTRACT_TYPE_OPTIONS = [
    "CDI",  # Permanent contract
    "CDD",  # Fixed-term contract
    "Contrat d'intérim",  # Temp agency contract
    "Temps partiel",  # Part-time
]

# IV.A "Liens personnels et familiaux" - nature_liens_familiaux
FAMILY_LINK_NATURE_OPTIONS = [
    "Spouse / partner in France",
    "Children in France",
    "Parents in France",
    "Siblings in France",
    "Other family ties in France",
]

# IV.A Type de titre de séjour du membre de la famille - type_titre_famille
FAMILY_MEMBER_TITLE_OPTIONS = [
    "French citizen",
    "Carte de résident",
    "Carte de séjour Vie privée et familiale",
    "Carte de séjour Salarié",
    "Carte de séjour Talent",
]

# EU/EEA/Swiss nationals benefit from free movement (guide, EU profile note).
# Used to decide visa exemption and spouse EU-citizenship coherence.
EU_EEA_SWISS_COUNTRIES = {
    "Portugal",
    "Italy",
    "Spain",
    "Romania",
    "Belgium",
    "Germany",
    "Poland",
    "Bulgaria",
    "Greece",
    "Netherlands",
    "Switzerland",
    "Iceland",
    "Norway",
    "Liechtenstein",
}

# Data from https://www.insee.fr/fr/statistiques/3633212#tableau-nass_radio1


AFRICA_COUNTRIES_PROPORTION = {
    "Algeria": 12.4,
    "Morocco": 11.7,
    "Tunisia": 4.9,
    "Comoros": 2.1,
    "Côte d'Ivoire": 2.1,
    "Senegal": 2.0,
    "Cameroon": 1.5,
    "Mali": 1.4,
    "Congo, The Democratic Republic of the": 1.3,
    "Congo": 1.2,
    "Madagascar": 1.2,
    "Guinea": 1.1,
    "Mauritius": 0.6,
    "Egypt": 0.5,
    "Cabo Verde": 0.5,
    "Togo": 0.4,
    "Benin": 0.4,
    "Gabon": 0.4,
    "Angola": 0.4,
    "Mauritania": 0.3,
}

EUROPE_COUNTRIES_PROPORTION = {
    "Portugal": 7.3,
    "Italy": 3.6,
    "Spain": 3.1,
    "United Kingdom": 1.9,
    "Romania": 1.9,
    "Belgium": 1.7,
    "Germany": 1.5,
    "Ukraine": 1.1,
    "Russia": 1.1,
    "Poland": 1.0,
    "Serbia": 1.0,
    "Switzerland": 0.8,
    "Moldova": 0.6,
    "Armenia": 0.5,
    "Netherlands": 0.5,
    "Albania": 0.5,
    "Bulgaria": 0.4,
    "Georgia": 0.3,
    "Bosnia and Herzegovina": 0.2,
    "Greece": 0.2,
}

ASIA_COUNTRIES_PROPORTION = {
    "Türkiye": 3.4,
    "China": 1.6,
    "Vietnam": 1.0,
    "Afghanistan": 0.9,
    "Sri Lanka": 0.8,
    "Lebanon": 0.8,
    "India": 0.8,
    "Syria": 0.7,
    "Cambodia": 0.7,
    "Pakistan": 0.5,
    "Bangladesh": 0.4,
    "Laos": 0.4,
    "Iran": 0.4,
    "Philippines": 0.3,
    "Thailand": 0.3,
    "Japan": 0.3,
    "Korea, Republic of": 0.2,
    "Iraq": 0.2,
    "Indonesia": 0.1,
    "Kazakhstan": 0.1,
}

AMERICA_COUNTRIES_PROPORTION = {
    "Haiti": 1.4,
    "Brazil": 1.0,
    "United States": 0.6,
    "Colombia": 0.6,
    "Canada": 0.2,
    "Mexico": 0.2,
    "Suriname": 0.2,
    "Peru": 0.2,
    "Argentina": 0.2,
    "Chile": 0.2,
}

COUNTRIES_PROPORTIONS = {
    **AFRICA_COUNTRIES_PROPORTION,
    **EUROPE_COUNTRIES_PROPORTION,
    **ASIA_COUNTRIES_PROPORTION,
    **AMERICA_COUNTRIES_PROPORTION,
}
COUNTRIES = list(COUNTRIES_PROPORTIONS.keys())

CITIES = allcities.cities

EDUCATION_DISTRIBUTION = {
    "No diploma": 0.05,
    "CAP / BEP": 0.06,
    "Baccalauréat / High School Diploma": 0.15,
    "BTS / DUT (Bac+2)": 0.18,
    "Licence / Bachelor's (Bac+3)": 0.20,
    "Master's (Bac+5)": 0.25,
    "Doctorat / PhD (Bac+8)": 0.08,
    "Grande École diploma": 0.02,
    "Other": 0.01,
}

TITRE_SEJOUR_OPTIONS = [
    "First-time application",
    "VLS-TS",
    "Carte de séjour",
    "Carte de résident",
]

# Sources:
#   VLS-TS: https://www.immigration.interieur.gouv.fr/limmigration-en-france/visas-en-france/visas-de-long-sejour-en-france
#   Cartes de séjour / résident: https://www.service-public.gouv.fr/particuliers/vosdroits/N110
#   Certificats de résidence algériens: https://www.service-public.gouv.fr/particuliers/vosdroits/F2257
#                                        https://www.service-public.gouv.fr/particuliers/vosdroits/F2215
# Note: Algerian nationals are NOT eligible for VLS-TS; they are covered by the 1968 Franco-Algerian agreement.

VLS_TS_TYPES = {
    "Conjoint de Français": "VLS-TS Conjoint de Français",
    "Conjoint (regroupement familial)": "VLS-TS Conjoint (regroupement familial)",
    "Travailleur salarié (CDI)": "VLS-TS Travailleur salarié (CDI)",
    "Travailleur salarié (CDD)": "VLS-TS Travailleur salarié (CDD)",
    "Talent": "Carte Talent",
    "Étudiant": "VLS-TS Étudiant",
    "Stagiaire": "VLS-TS Stagiaire",
    "Entrepreneur / Profession libérale": "VLS-TS Entrepreneur / Profession libérale",
    "Visiteur": "VLS-TS Visiteur",
    "Jeune au pair": "VLS-TS Jeune au pair",
    "Salarié détaché ICT": "VLS-TS Salarié détaché ICT",
}

# Carte de séjour types mapped by professional/personal situation
# Source: https://www.service-public.gouv.fr/particuliers/vosdroits/F16922
CARTE_TALENT_SUBTYPES = [
    "Carte de séjour Talent - Salarié qualifié",
    "Carte de séjour Talent - Salarié d'entreprise innovante",
    "Carte de séjour Talent - Salarié en mission",
    "Carte de séjour Talent - Carte Bleue Européenne",
    "Carte de séjour Talent - Professions médicales et de la pharmacie",
    "Carte de séjour Talent - Chercheur",
    "Carte de séjour Talent - Porteur de projet",
    "Carte de séjour Talent - Mandataire social",
    "Carte de séjour Talent - Profession artistique et culturelle",
]

# Education levels that meet the Talent minimum requirement (Master's or equivalent)
EDUCATION_MASTER_OR_ABOVE = {
    "Master's (Bac+5)",
    "Doctorat / PhD (Bac+8)",
    "Grande École diploma",
}


CARTE_SEJOUR_TYPES = {
    "Student": "Carte de séjour Étudiant",
    "Employed (permanent)": "Carte de séjour Salarié",
    "Employed (fixed-term)": "Carte de séjour Travailleur temporaire",
    "Self-employed / Freelance": "Carte de séjour Entrepreneur / Profession libérale",
    "Intern": "Carte de séjour Stagiaire",
    "Apprentice": "Carte de séjour Stagiaire",
    "Other": "Carte de séjour Visiteur",
    "Conjoint de Français": "Carte de séjour Vie privée et familiale",
}

CARTE_RESIDENT_TYPES = [
    "Carte de résident",
    "Carte de résident longue durée - UE",
    "Carte de résident permanent",
]

# Algerian nationals have a separate system under the 1968 Franco-Algerian agreement.
# They receive "certificats de résidence" instead of cartes de séjour / cartes de résident.
CERTIFICAT_RESIDENCE_1AN_TYPES = {
    "Student": "Certificat de résidence 1 an - Étudiant",
    "Employed (permanent)": "Certificat de résidence 1 an - Salarié",
    "Employed (fixed-term)": "Certificat de résidence 1 an - Travailleur temporaire",
    "Self-employed / Freelance": "Certificat de résidence 1 an - Entrepreneur / Profession libérale",
    "Intern": "Certificat de résidence 1 an - Stagiaire",
    "Apprentice": "Certificat de résidence 1 an - Stagiaire",
    "Other": "Certificat de résidence 1 an - Visiteur",
    "Conjoint de Français": "Certificat de résidence 1 an - Conjoint de Français",
}

CERTIFICAT_RESIDENCE_10ANS_TYPES = [
    "Certificat de résidence 10 ans - Conjoint de Français",
    "Certificat de résidence 10 ans - Parent d'enfant français",
    "Certificat de résidence 10 ans - Ascendant de Français",
    "Certificat de résidence 10 ans - Regroupement familial",
    "Certificat de résidence 10 ans - Résident de longue durée",
    "Certificat de résidence 10 ans - Accidenté du travail",
]


def random_birth_date():
    year = random.randint(1956, 2008)
    month = random.randint(1, 12)
    if month == 2:
        day = random.randint(1, 28)
    elif month in [4, 6, 9, 11]:
        day = random.randint(1, 30)
    else:
        day = random.randint(1, 31)
    return f"{year}-{month:02d}-{day:02d}"


def random_date_from_today(max_years_in_future=10):
    today = datetime.now()
    year = random.randint(today.year, today.year + max_years_in_future)
    month = random.randint(1, 12)
    if month == 2:
        day = random.randint(1, 28)
    elif month in [4, 6, 9, 11]:
        day = random.randint(1, 30)
    else:
        day = random.randint(1, 31)
    return f"{year}-{month:02d}-{day:02d}"


def get_nationality():
    return random.choices(
        COUNTRIES,
        weights=[COUNTRIES_PROPORTIONS[country] for country in COUNTRIES],
        k=1,
    )[0]


def get_country_of_residence(nationality):
    country_of_residence_random = random.random()
    country_of_residence = (
        "France"
        if country_of_residence_random > 2 / 3
        else (
            random.choice(COUNTRIES)
            if country_of_residence_random < 1 / 3
            else nationality
        )
    )
    return country_of_residence


def get_random_city(cities):
    sorted_cities = sorted(cities, key=lambda c: c.name)
    city = random.choices(
        sorted_cities,
        weights=[c.population for c in sorted_cities],
        k=1,
    )[0]
    return f"{city.name}, {city.admin2_code}"


def filter_cities_by_country(country_name):
    """Filter cities by country name, trying multiple name formats."""
    country_code = None
    if country_name == "Russia":
        country_name = "Russian Federation"

    # Try different country name attributes
    for attr in ["name", "common_name", "official_name"]:
        try:
            country_obj = pycountry.countries.get(**{attr: country_name})
            if country_obj:
                country_code = country_obj.alpha_2
                break
        except Exception:
            continue

    if not country_code:
        raise ValueError(f"Could not find country code for: {country_name}")

    try:
        return CITIES.filter(country_code=country_code)
    except Exception as e:
        raise ValueError(f"Error filtering cities for {country_name}: {e}")


def get_place_of_birth(nationality, country_of_residence):
    city_proba = random.random()
    if city_proba > 0.2:
        birth_country = nationality
    else:
        birth_country = country_of_residence
    random_city = get_random_city(filter_cities_by_country(birth_country))
    return (
        random_city.split(",")[0],
        random_city.split(",")[1].strip(),
        birth_country,
    )


def get_random_city_from_country(country_of_residence):
    random_city = get_random_city(filter_cities_by_country(country_of_residence))
    return random_city.split(",")[0], random_city.split(",")[1].strip()


def get_postal_code_from_city(city):
    return city.split(",")[1].strip() if "," in city else None


def get_education_level():
    return random.choices(
        list(EDUCATION_DISTRIBUTION.keys()),
        weights=list(EDUCATION_DISTRIBUTION.values()),
        k=1,
    )[0]


def _degree_obtained_in_france(education, country_of_residence, time_in_france):
    """Whether the applicant's highest degree was obtained in France (diplome_france).
    Impossible without a diploma; likelier the longer the applicant has lived in
    France, and low (but non-zero) for those still residing abroad."""
    if education == "No diploma":
        return False
    if country_of_residence == "France":
        # ~0.35 on arrival, rising toward ~0.75 after ~10 years in France.
        p = 0.35 + min(time_in_france, 10) * 0.04
    else:
        p = 0.10  # studied in France then left
    return random.random() < p


def get_marital_status():
    return random.choice(MARITAL_STATUS_OPTIONS)


def is_talent_eligible(professional_status, education):
    """Check if the applicant meets Carte Talent minimum conditions (Master's or equivalent)."""
    return education in EDUCATION_MASTER_OR_ABOVE and professional_status in (
        "Employed (permanent)",
        "Employed (fixed-term)",
        "Self-employed / Freelance",
    )


def get_talent_subtype(professional_status):
    """Return a random Carte Talent subtype coherent with the applicant's professional status."""
    if professional_status == "Self-employed / Freelance":
        return "Carte de séjour Talent - Porteur de projet"
    return random.choice(CARTE_TALENT_SUBTYPES)


def get_vls_ts_type(professional_status, marital_status, spouse_is_french, education):
    """Return the specific VLS-TS type coherent with the applicant's situation."""
    if marital_status in ["Married", "Civil Partnership (PACS)"] and spouse_is_french:
        return VLS_TS_TYPES["Conjoint de Français"]
    if is_talent_eligible(professional_status, education) and random.random() < 0.3:
        return VLS_TS_TYPES["Talent"]
    mapping = {
        "Student": VLS_TS_TYPES["Étudiant"],
        "Employed (permanent)": VLS_TS_TYPES["Travailleur salarié (CDI)"],
        "Employed (fixed-term)": random.choice(
            [
                VLS_TS_TYPES["Travailleur salarié (CDI)"],
                VLS_TS_TYPES["Travailleur salarié (CDD)"],
            ]
        ),
        "Self-employed / Freelance": VLS_TS_TYPES["Entrepreneur / Profession libérale"],
        "Intern": VLS_TS_TYPES["Stagiaire"],
        "Apprentice": VLS_TS_TYPES["Stagiaire"],
        "Other": VLS_TS_TYPES["Visiteur"],
    }
    return mapping.get(professional_status, VLS_TS_TYPES["Visiteur"])


def get_carte_sejour_type(
    professional_status, marital_status, spouse_is_french, education
):
    """Return the specific Carte de séjour type coherent with the applicant's situation."""
    if marital_status in ["Married", "Civil Partnership (PACS)"] and spouse_is_french:
        return CARTE_SEJOUR_TYPES["Conjoint de Français"]
    if is_talent_eligible(professional_status, education) and random.random() < 0.3:
        return get_talent_subtype(professional_status)
    return CARTE_SEJOUR_TYPES.get(
        professional_status, "Carte de séjour Vie privée et familiale"
    )


def get_carte_resident_type(time_in_france):
    """Return the appropriate Carte de résident type based on time spent in France."""
    if time_in_france >= 7:
        return random.choices(CARTE_RESIDENT_TYPES, k=1)[0]
    elif time_in_france >= 5:
        return random.choices(CARTE_RESIDENT_TYPES[:2], k=1)[0]
    else:
        return "Carte de résident"


def get_algerian_certificat_type(
    professional_status, marital_status, spouse_is_french, time_in_france
):
    """Return the appropriate certificat de résidence type for Algerian nationals."""
    if time_in_france >= 10:
        if (
            marital_status in ["Married", "Civil Partnership (PACS)"]
            and spouse_is_french
        ):
            return "Certificat de résidence 10 ans - Conjoint de Français"
        return random.choice(CERTIFICAT_RESIDENCE_10ANS_TYPES)
    else:
        if (
            marital_status in ["Married", "Civil Partnership (PACS)"]
            and spouse_is_french
        ):
            return CERTIFICAT_RESIDENCE_1AN_TYPES["Conjoint de Français"]
        return CERTIFICAT_RESIDENCE_1AN_TYPES.get(
            professional_status,
            "Certificat de résidence 1 an - Vie privée et familiale",
        )


def get_current_titre_sejour(
    nationality,
    country_of_residence,
    professional_status,
    marital_status,
    spouse_is_french,
    education,
    time_in_france=0,
):
    if country_of_residence != "France":
        return "First-time application"

    # Algerian nationals are governed by the 1968 Franco-Algerian agreement
    # They are NOT eligible for Carte Talent
    if nationality == "Algeria":
        return get_algerian_certificat_type(
            professional_status, marital_status, spouse_is_french, time_in_france
        )

    # Weight the category by time already spent in France:
    # - VLS-TS: entry-level, valid ≤ 12 months → only realistic in year 0–1
    # - Carte de séjour: 1-year (or 4-year Talent) → typical for 1–6 years
    # - Carte de résident: 10-year → requires 3+ years (standard), 5+ (longue durée), 7+ (permanent)
    if time_in_france <= 1:
        weights = [0.55, 0.45, 0.00]
    elif time_in_france <= 3:
        weights = [0.05, 0.82, 0.13]
    elif time_in_france <= 6:
        weights = [0.00, 0.60, 0.40]
    else:
        weights = [0.00, 0.30, 0.70]

    chosen = random.choices(
        ["VLS-TS", "Carte de séjour", "Carte de résident"], weights=weights, k=1
    )[0]
    if chosen == "VLS-TS":
        return get_vls_ts_type(
            professional_status, marital_status, spouse_is_french, education
        )
    elif chosen == "Carte de séjour":
        return get_carte_sejour_type(
            professional_status, marital_status, spouse_is_french, education
        )
    else:
        return get_carte_resident_type(time_in_france)


def random_date_between_months(min_months, max_months):
    today = datetime.now()
    min_days = int(min_months * 30.44)
    max_days = int(max_months * 30.44)
    delta_days = random.randint(min_days, max_days)
    future_date = today + pd.Timedelta(days=delta_days)
    return future_date.strftime("%Y-%m-%d")


def get_expiration_date(current_titre_sejour):
    if current_titre_sejour == "First-time application":
        return None

    close = random.random() < 0.90  # 90 % chance of close expiration across all types

    if current_titre_sejour.startswith("VLS-TS"):
        # Valid 3–12 months total; holder is about to convert → 1–3 months left
        return (
            random_date_between_months(1, 3)
            if close
            else random_date_between_months(3, 12)
        )

    if "Talent" in current_titre_sejour:
        # Carte Talent pluriannuelle: 4-year card
        return (
            random_date_between_months(1, 4)
            if close
            else random_date_between_months(4, 48)
        )

    if current_titre_sejour.startswith(
        "Carte de résident"
    ) or current_titre_sejour.startswith("Certificat de résidence 10 ans"):
        # 10-year card; close means expiring within the next semester
        return (
            random_date_between_months(1, 6)
            if close
            else random_date_between_months(6, 120)
        )

    if current_titre_sejour.startswith("Certificat de résidence Conjoint"):
        # 10-year retiree certificate
        return (
            random_date_between_months(1, 6)
            if close
            else random_date_between_months(6, 120)
        )

    # Carte de séjour (1-year) and certificat de résidence 1 an
    return (
        random_date_between_months(1, 4) if close else random_date_between_months(4, 12)
    )


def derive_professional_status(residence_purpose, contract_type):
    """Map the guide's motif + contract type onto the internal professional-status
    label used by the titre-de-séjour selection logic."""
    if residence_purpose == "Profession indépendante":
        return "Self-employed / Freelance"
    if residence_purpose == "Travail salarié":
        return "Employed (permanent)" if contract_type == "CDI" else "Employed (fixed-term)"
    return "Other"  # Vie privée et familiale


def get_age(date_of_birth):
    birth = datetime.strptime(date_of_birth, "%Y-%m-%d")
    today = datetime.now()
    return (
        today.year
        - birth.year
        - ((today.month, today.day) < (birth.month, birth.day))
    )


def get_first_entry_date(time_in_france):
    """Date of first entry in France, roughly `time_in_france` years ago."""
    if time_in_france <= 0:
        return None
    today = datetime.now()
    days_ago = max(30, int(time_in_france * 365.25) + random.randint(-120, 120))
    return (today - pd.Timedelta(days=days_ago)).strftime("%Y-%m-%d")


def get_issue_date(current_titre_sejour, expiration_date):
    """Delivery date derived from the expiration date and the card's validity."""
    if expiration_date is None or current_titre_sejour == "First-time application":
        return None
    exp = datetime.strptime(expiration_date, "%Y-%m-%d")
    if current_titre_sejour.startswith("VLS-TS"):
        validity_months = 12
    elif "Talent" in current_titre_sejour:
        validity_months = 48
    elif current_titre_sejour.startswith("Carte de résident") or (
        "10 ans" in current_titre_sejour
    ):
        validity_months = 120
    else:  # 1-year cartes de séjour and certificats de résidence 1 an
        validity_months = 12
    issue = exp - pd.Timedelta(days=int(validity_months * 30.44))
    return issue.strftime("%Y-%m-%d")


def get_number_of_titles_obtained(current_titre_sejour, time_in_france):
    if current_titre_sejour == "First-time application":
        return 0
    return random.randint(1, max(1, time_in_france))


def get_objective_procedure(current_titre_sejour, currently_legal):
    """objectif_demarche, coherent with the current titre and legal situation."""
    if current_titre_sejour == "First-time application":
        return "First-time application"
    if currently_legal is False:
        return "Regularization"
    return random.choices(
        ["Renewal", "Change of status", "Regularization"],
        weights=[0.70, 0.20, 0.10],
        k=1,
    )[0]


def get_children_ages(dependent_children):
    if dependent_children <= 0:
        return None
    return [random.randint(0, 20) for _ in range(dependent_children)]


def get_entry_visa_type(nationality, entered_france):
    """type_visa_entree. EU/EEA/Swiss nationals enter without a visa."""
    if not entered_france:
        return None
    if nationality in EU_EEA_SWISS_COUNTRIES:
        return "No visa required (free movement)"
    return random.choice(ENTRY_VISA_TYPES)


# =============================================================================
# Coherence rules (see "Régles de Cohérence_V0.xlsx")
# enforce_coherence() rewrites a generated profile so it satisfies every rule;
# check_coherence() returns the ids of any rule still violated (used in tests).
# =============================================================================

_DATE_FMT = "%Y-%m-%d"

# Maximum legal validity of a titre de séjour, in months, by category.
_TITRE_MAX_MONTHS = {
    "vls_ts": 12,  # T7
    "travailleur_temporaire": 12,  # T2 (and = CDD duration, T1)
    "cst_salarie": 12,  # T3
    "carte_1an": 12,
    "visiteur": 12,
    "talent": 48,  # T4 / T6 (carte pluriannuelle / passeport talent)
    "resident": 120,  # T5
}


def _parse_date(value):
    return datetime.strptime(value, _DATE_FMT) if value else None


def _fmt_date(dt):
    return dt.strftime(_DATE_FMT)


def _add_months(dt, months):
    return dt + pd.Timedelta(days=int(months * 30.44))


def _titre_category(titre):
    """Classify a currentTitreSejour string into a coherence category."""
    if not titre or titre == "First-time application":
        return "none"
    if "Talent" in titre:
        return "talent"
    if titre.startswith("VLS-TS"):
        return "vls_ts"
    if "Travailleur temporaire" in titre:
        return "travailleur_temporaire"
    if titre.startswith("Carte de résident") or "résidence 10 ans" in titre:
        return "resident"
    if "Visiteur" in titre:
        return "visiteur"
    if "Salarié" in titre:
        return "cst_salarie"
    return "carte_1an"


def enforce_coherence(p, born_in_france=False):
    """Rewrite the profile in place so it satisfies every coherence rule."""
    today = datetime.now()
    age = get_age(p["dateOfBirth"])

    # --- S9: living abroad => no time accrued / no presence in France --------
    if p["countryOfResidence"] != "France":
        p["timeInFrance"] = 0
        p["firstEntryDate"] = None
        p["continuousPresence"] = None
        p["exitsOver6Months"] = None

    # --- I3: born in France => firstEntryDate has no meaning as an "entry" ----
    if born_in_france and p["firstEntryDate"] is not None:
        p["firstEntryDate"] = p["dateOfBirth"]
        # Our timeInFrance model (0-10y of recent presence) cannot express
        # lifelong presence, so continuous presence is not asserted here.
        p["continuousPresence"] = False

    # --- Family (F1, F2, F5, F3, F4) -----------------------------------------
    if p["maritalStatus"] == "Single":
        p["spouseIsFrenchCitizen"] = None
        p["spouseIsEUCitizen"] = None
        p["relationDurationYears"] = None
    if p["maritalStatus"] in ("Divorced", "Widowed"):
        p["relationDurationYears"] = None
    if p["dependentChildren"] == 0:
        p["childrenAreFrenchCitizens"] = None
        p["childrenAges"] = None
    if p["relationDurationYears"] is not None and p["relationDurationYears"] >= age:
        p["relationDurationYears"] = max(0, age - 1)
    if p["childrenAges"]:
        p["childrenAges"] = [min(a, max(0, age - 1)) for a in p["childrenAges"]]

    # --- Contract (C1, C2, C5) -----------------------------------------------
    if p["contractType"] == "CDI":
        p["contractDurationMonths"] = None  # C1
    if p["contractType"] == "CDD" and not p["contractDurationMonths"]:
        p["contractDurationMonths"] = random.randint(1, 24)  # C2
    if p["proposedSalary"] is not None:
        p["proposedSalary"] = max(21876.40, p["proposedSalary"])  # C5

    # --- Identity: EU nationals (I2, B2) -------------------------------------
    is_eu = p["nationality"] in EU_EEA_SWISS_COUNTRIES
    if is_eu:
        p["oqtfIssued"] = None  # I2
        if _titre_category(p["currentTitreSejour"]) != "none":  # B2
            p["currentTitreSejour"] = None
            p["currentTitreSejourExpirationDate"] = None
            p["currentTitreSejourIssueDate"] = None
            p["numberOfTitlesObtained"] = 0
        p["currentlyLegal"] = True
        p["objectiveProcedure"] = "First-time application"

    # --- Identity: Algerian nationals (I1) -----------------------------------
    if p["nationality"] == "Algeria":
        titre = p["currentTitreSejour"]
        if titre and not titre.startswith("Certificat") and titre != "First-time application":
            p["currentTitreSejour"] = "Certificat de résidence 1 an - Salarié"

    cat = _titre_category(p["currentTitreSejour"])
    obj = p["objectiveProcedure"]

    def _clear_titre():
        nonlocal cat
        p["currentTitreSejour"] = "First-time application"
        p["currentTitreSejourExpirationDate"] = None
        p["currentTitreSejourIssueDate"] = None
        cat = "none"

    # --- Contract vs target titre (C3, C4) - before the séjour-status rules,
    # because a temp-worker titre may be promoted to a CST salarié here. -------
    if cat == "travailleur_temporaire":
        duration = p["contractDurationMonths"] or 0
        if p["contractType"] == "CDI" or (
            p["contractType"] == "CDD" and duration > 12
        ):
            p["currentTitreSejour"] = "Carte de séjour Salarié"
            cat = "cst_salarie"

    # --- Séjour status / objective (S1, S3, S11, S6, S4, S2, S5) -------------
    if obj == "First-time application" and cat not in ("none", "vls_ts"):  # S1
        _clear_titre()
        p["numberOfTitlesObtained"] = 0
    if obj == "Change of status" and cat == "none":  # S3
        p["objectiveProcedure"] = obj = "First-time application"
    if cat == "resident" and obj == "Change of status":  # S11
        p["objectiveProcedure"] = obj = "Renewal"
    if cat == "visiteur" and obj == "Change of status":  # S6
        p["objectiveProcedure"] = obj = "Renewal"
    if obj == "Regularization":  # S4 (+ implies no active titre)
        p["currentlyLegal"] = False
        if cat != "none":
            _clear_titre()
    if obj == "Renewal" and p["numberOfTitlesObtained"] == 0:  # S2
        p["numberOfTitlesObtained"] = 1
    if (  # S5: >3 renewals of a CST salarié => move to a long-stay titre
        cat == "cst_salarie"
        and obj == "Renewal"
        and p["numberOfTitlesObtained"] >= 4
    ):
        if p["nationality"] == "Algeria":  # keep the Algerian regime (I1)
            p["currentTitreSejour"] = "Certificat de résidence 10 ans - Résident de longue durée"
        else:
            p["currentTitreSejour"] = "Carte de résident"
        cat = "resident"

    # --- Presence prerequisites (S8, T11, T12) -------------------------------
    if (
        obj in ("Renewal", "Regularization")
        and p["countryOfResidence"] == "France"
        and p["timeInFrance"] == 0
    ):
        p["timeInFrance"] = 1  # S8
    if cat == "resident" and p["countryOfResidence"] == "France" and p["timeInFrance"] < 5:
        p["timeInFrance"] = 5  # T11
    if cat == "talent" and p["countryOfResidence"] == "France" and p["timeInFrance"] < 1:
        p["timeInFrance"] = 1  # T12

    # --- Continuous presence vs exits (S10) ----------------------------------
    if p["exitsOver6Months"] and p["continuousPresence"]:
        p["continuousPresence"] = False

    # --- firstEntryDate coherence (T13, T15, presence) -----------------------
    if p["firstEntryDate"] and _parse_date(p["firstEntryDate"]) > today:
        p["firstEntryDate"] = _fmt_date(today)  # T13
    if p["countryOfResidence"] == "France" and not born_in_france and (
        p["continuousPresence"] or (p["timeInFrance"] > 0 and p["firstEntryDate"] is None)
    ):
        # T15: if continuous, timeInFrance must match firstEntryDate exactly.
        p["firstEntryDate"] = _fmt_date(today - pd.Timedelta(days=p["timeInFrance"] * 365))

    # --- Titre dates (T1-T9, T14) --------------------------------------------
    if cat == "none":
        p["currentTitreSejourIssueDate"] = None
        p["currentTitreSejourExpirationDate"] = None
    else:
        cap_months = _TITRE_MAX_MONTHS[cat]
        first_entry = _parse_date(p["firstEntryDate"])

        # Issue date: in the past (T9), on/after the first entry (T14).
        issue = _parse_date(p["currentTitreSejourIssueDate"])
        if issue is None or issue > today:
            issue = today - pd.Timedelta(days=random.randint(30, int(cap_months * 30.44)))
        if first_entry and issue < first_entry:
            issue = min(first_entry + pd.Timedelta(days=random.randint(0, 60)), today)

        # Expiration date within the legal cap (T1-T7) and after issue (T8).
        max_exp = _add_months(issue, cap_months)
        if cat == "travailleur_temporaire" and p["contractStartDate"] and p["contractDurationMonths"]:
            # T1: expiration = contract start + CDD duration (bounded by the cap).
            exp = _add_months(_parse_date(p["contractStartDate"]), p["contractDurationMonths"])
        elif random.random() < 0.9:
            exp = today + pd.Timedelta(days=random.randint(15, 180))  # about to expire
        else:
            exp = issue + pd.Timedelta(
                days=random.randint(int(cap_months * 30.44 * 0.5), int(cap_months * 30.44))
            )
        exp = min(exp, max_exp)
        if exp <= issue:
            exp = issue + pd.Timedelta(days=30)

        p["currentTitreSejourIssueDate"] = _fmt_date(issue)
        p["currentTitreSejourExpirationDate"] = _fmt_date(exp)

    # --- Contract start date (T10, C7) ---------------------------------------
    if p["contractStartDate"]:
        if (
            p["objectiveProcedure"] == "Renewal"
            and p["currentTitreSejourExpirationDate"]
            and _parse_date(p["contractStartDate"])
            > _parse_date(p["currentTitreSejourExpirationDate"])
        ):
            p["contractStartDate"] = p["currentTitreSejourExpirationDate"]  # T10
        if (
            p["firstEntryDate"]
            and _parse_date(p["contractStartDate"]) < _parse_date(p["firstEntryDate"])
        ):
            p["contractStartDate"] = p["firstEntryDate"]  # C7

    # --- Legal status vs active titre (S7) -----------------------------------
    if (
        p["currentlyLegal"] is False
        and cat != "none"
        and p["oqtfIssued"] is not True
        and p["currentTitreSejourExpirationDate"]
        and _parse_date(p["currentTitreSejourExpirationDate"]) > today
    ):
        p["currentlyLegal"] = True

    # --- OQTF block (B1) - overrides the objective ---------------------------
    if p["oqtfIssued"] is True:
        p["objectiveProcedure"] = "Blocage OQTF"
        p["currentlyLegal"] = False
        _clear_titre()

    return p


def check_coherence(p, born_in_france=False):
    """Return the ids of coherence rules the profile violates (empty == coherent)."""
    v = []
    today = datetime.now()
    age = get_age(p["dateOfBirth"])
    cat = _titre_category(p["currentTitreSejour"])
    obj = p["objectiveProcedure"]
    is_eu = p["nationality"] in EU_EEA_SWISS_COUNTRIES
    issue = _parse_date(p["currentTitreSejourIssueDate"])
    exp = _parse_date(p["currentTitreSejourExpirationDate"])
    first_entry = _parse_date(p["firstEntryDate"])
    start = _parse_date(p["contractStartDate"])
    active_titre = cat != "none" and exp is not None and exp > today

    # Temporal
    if issue and exp and cat in _TITRE_MAX_MONTHS:
        if (exp - issue).days > _TITRE_MAX_MONTHS[cat] * 30.44 + 1:
            v.append("T2-7")
    if issue and exp and exp < issue:
        v.append("T8")
    if issue and issue > today:
        v.append("T9")
    if obj == "Renewal" and start and exp and start > exp:
        v.append("T10")
    if cat == "resident" and p["countryOfResidence"] == "France" and p["timeInFrance"] < 5:
        v.append("T11")
    if cat == "talent" and p["countryOfResidence"] == "France" and p["timeInFrance"] < 1:
        v.append("T12")
    if first_entry and first_entry > today:
        v.append("T13")
    if first_entry and issue and issue < first_entry:
        v.append("T14")
    if (
        p["continuousPresence"]
        and first_entry
        and (today - first_entry).days // 365 != p["timeInFrance"]
    ):
        v.append("T15")

    # Séjour status
    if obj == "First-time application" and cat not in ("none", "vls_ts"):
        v.append("S1")
    if obj == "Renewal" and p["numberOfTitlesObtained"] == 0:
        v.append("S2")
    if obj == "Change of status" and cat == "none":
        v.append("S3")
    if obj == "Regularization" and p["currentlyLegal"] is True:
        v.append("S4")
    if cat == "cst_salarie" and obj == "Renewal" and p["numberOfTitlesObtained"] >= 4:
        v.append("S5")
    if cat == "visiteur" and obj == "Change of status":
        v.append("S6")
    if p["currentlyLegal"] is False and active_titre and p["oqtfIssued"] is not True:
        v.append("S7")
    if (
        obj in ("Renewal", "Regularization")
        and p["countryOfResidence"] == "France"
        and p["timeInFrance"] == 0
    ):
        v.append("S8")
    if p["countryOfResidence"] != "France" and p["timeInFrance"] > 0:
        v.append("S9")
    if p["exitsOver6Months"] and p["continuousPresence"]:
        v.append("S10")
    if cat == "resident" and obj == "Change of status":
        v.append("S11")

    # Identity
    if p["nationality"] == "Algeria" and cat in ("talent", "resident", "cst_salarie") and (
        p["currentTitreSejour"] or ""
    ).count("Certificat") == 0:
        v.append("I1")
    if is_eu and p["oqtfIssued"] is True:
        v.append("I2")
    if born_in_france and first_entry and p["firstEntryDate"] != p["dateOfBirth"]:
        v.append("I3")
    if is_eu and cat in ("cst_salarie", "resident", "talent", "vls_ts", "visiteur", "carte_1an", "travailleur_temporaire"):
        v.append("B2")

    # Contract
    if p["contractType"] == "CDI" and p["contractDurationMonths"] is not None:
        v.append("C1")
    if p["contractType"] == "CDD" and not p["contractDurationMonths"]:
        v.append("C2")
    if p["proposedSalary"] is not None and p["proposedSalary"] < 21876.40:
        v.append("C5")
    if start and first_entry and start < first_entry:
        v.append("C7")

    # Family
    if p["maritalStatus"] == "Single" and p["spouseIsFrenchCitizen"] is not None:
        v.append("F1")
    if p["dependentChildren"] == 0 and (
        p["childrenAreFrenchCitizens"] is not None or p["childrenAges"] is not None
    ):
        v.append("F2")
    if p["relationDurationYears"] is not None and p["relationDurationYears"] >= age:
        v.append("F3")
    if p["childrenAges"] and max(p["childrenAges"]) >= age:
        v.append("F4")
    if p["maritalStatus"] in ("Divorced", "Widowed") and p["relationDurationYears"] is not None:
        v.append("F5")

    # Blocage
    if p["oqtfIssued"] is True and obj != "Blocage OQTF":
        v.append("B1")

    return v


def generate_applicant_profile():
    # --- I. Identity ---------------------------------------------------------
    date_of_birth = random_birth_date()
    nationality = get_nationality()
    country_of_residence = get_country_of_residence(nationality)
    place_of_birth, _postal_code_of_birth, birth_country = get_place_of_birth(
        nationality, country_of_residence
    )
    city_of_residence, postal_code_of_residence = get_random_city_from_country(
        country_of_residence
    )
    resides_in_france = country_of_residence == "France"
    if not resides_in_france:
        # INSEE convention: foreign residence is coded with département "99".
        postal_code_of_residence = "99"
    marital_status = get_marital_status()
    is_couple = marital_status in ["Married", "Civil Partnership (PACS)"]
    education = get_education_level()

    # --- III. Residence purpose (motif) drives the conditional fields --------
    residence_purpose = random.choices(
        RESIDENCE_PURPOSE_OPTIONS, weights=RESIDENCE_PURPOSE_WEIGHTS, k=1
    )[0]
    is_work = residence_purpose == "Travail salarié"
    is_self_employed = residence_purpose == "Profession indépendante"
    is_family = residence_purpose == "Vie privée et familiale"
    has_job_offer = is_work or is_self_employed

    contract_type = random.choice(CONTRACT_TYPE_OPTIONS) if is_work else None
    contract_duration_months = None
    if contract_type == "CDD":
        contract_duration_months = random.randint(3, 36)
    elif contract_type == "Contrat d'intérim":
        contract_duration_months = random.randint(1, 18)

    professional_status = derive_professional_status(residence_purpose, contract_type)

    # --- II. Presence in France ---------------------------------------------
    time_in_france = (
        random.choice(YEARS_LIVING_IN_FRANCE) if resides_in_france else 0
    )
    entered_france = resides_in_france or time_in_france > 0
    currently_legal = random.random() < 0.85 if resides_in_france else None
    oqtf_issued = (
        None
        if not resides_in_france
        else (random.random() < 0.40 if currently_legal is False else random.random() < 0.03)
    )

    # --- Family situation ----------------------------------------------------
    spouse_is_french = random.choice([True, False]) if is_couple else None
    spouse_is_eu = (
        None
        if not is_couple
        else (True if spouse_is_french else random.random() < 0.30)
    )
    relation_duration_years = None
    if is_couple:
        max_years = max(0, get_age(date_of_birth) - 18)
        relation_duration_years = random.randint(0, min(25, max_years))
    dependent_children = random.randint(0, 4)
    children_are_french = (
        (random.random() < 0.95 if spouse_is_french else random.random() < 0.05)
        if dependent_children > 0
        else None
    )
    contribution_education_support = (
        random.random() < 0.80 if dependent_children > 0 else None
    )
    family_links_nature = (
        random.choice(FAMILY_LINK_NATURE_OPTIONS) if is_family else None
    )
    family_title_type = (
        random.choice(FAMILY_MEMBER_TITLE_OPTIONS) if is_family else None
    )

    # --- Current titre de séjour --------------------------------------------
    current_titre_sejour = get_current_titre_sejour(
        nationality,
        country_of_residence,
        professional_status,
        marital_status,
        spouse_is_french,
        education,
        time_in_france,
    )
    expiration_date = get_expiration_date(current_titre_sejour)

    # --- IV.B/C Job offer ----------------------------------------------------
    city_of_job, postal_code_of_job = (
        get_random_city_from_country("France") if has_job_offer else (None, None)
    )
    job_department = postal_code_of_job if has_job_offer else None

    profile = {
        # I. Identity
        "nationality": nationality,
        "dateOfBirth": date_of_birth,
        "placeOfBirth": place_of_birth,
        "countryOfResidence": country_of_residence,
        "cityOfResidence": city_of_residence,
        "postalCodeOfResidence": postal_code_of_residence,
        "cityOfResidenceInFrance": city_of_residence if resides_in_france else None,
        # II. Presence in France
        "timeInFrance": time_in_france,
        "firstEntryDate": get_first_entry_date(time_in_france),
        "continuousPresence": (random.random() < 0.80) if entered_france else None,
        "exitsOver6Months": (random.random() < 0.15) if entered_france else None,
        "entryVisaType": get_entry_visa_type(nationality, entered_france),
        "currentlyLegal": currently_legal,
        "oqtfIssued": oqtf_issued,
        # III. Residence purpose (motif)
        "residencePurpose": residence_purpose,
        # IV.A Family situation
        "maritalStatus": marital_status,
        "spouseIsFrenchCitizen": spouse_is_french,
        "spouseIsEUCitizen": spouse_is_eu,
        "relationDurationYears": relation_duration_years,
        "dependentChildren": dependent_children,
        "childrenAges": get_children_ages(dependent_children),
        "childrenAreFrenchCitizens": children_are_french,
        "contributionEducationSupport": contribution_education_support,
        "familyLinksNature": family_links_nature,
        "familyTitleType": family_title_type,
        # I. Objective & current titre
        "objectiveProcedure": get_objective_procedure(
            current_titre_sejour, currently_legal
        ),
        "currentTitreSejour": current_titre_sejour,
        "currentTitreSejourExpirationDate": expiration_date,
        "currentTitreSejourIssueDate": get_issue_date(
            current_titre_sejour, expiration_date
        ),
        "numberOfTitlesObtained": get_number_of_titles_obtained(
            current_titre_sejour, time_in_france
        ),
        # Education
        "highestEducation": education,
        "degreeRecognizedInFrance": _degree_obtained_in_france(
            education, country_of_residence, time_in_france
        ),
        "educationJobLink": (random.random() < 0.65) if has_job_offer else None,
        # IV.B Job offer
        "contractType": contract_type,
        "contractDurationMonths": contract_duration_months,
        "proposedSalary": (
            max(21876.40, int(stats.skewnorm.rvs(a=3) * 15000 + 35000))
            if has_job_offer
            else None
        ),
        "highlyDemandedSector": random.choice([True, False]) if is_work else None,
        "jobDepartment": job_department,
        "contractStartDate": random_date_between_months(1, 6) if has_job_offer else None,
        "cityOfJob": city_of_job,
        "postalCodeOfJob": postal_code_of_job,
    }
    enforce_coherence(profile, born_in_france=birth_country == "France")
    return profile


if __name__ == "__main__":
    from utils import plot_functions

    random.seed(42)
    np.random.seed(42)
    nb_applicants = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    applicants = [
        generate_applicant_profile()
        for _ in tqdm(range(nb_applicants), desc="Generating applicant profiles")
    ]
    # Create img directory if it doesn't exist
    os.makedirs("img", exist_ok=True)

    # Prepare data for plotting
    df = pd.DataFrame(applicants)
    date = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("Generating plots...")
    plot_functions.plot_nationality_distribution(df, f"nationality_distribution_{date}")
    plot_functions.plot_country_of_residence(df, f"country_of_residence_{date}")
    plot_functions.plot_education_level(df, f"education_level_{date}")
    plot_functions.plot_salary_distribution(df, f"salary_distribution_{date}")

    os.makedirs("applicant_profiles", exist_ok=True)
    json_filename = f"applicant_profiles/applicant_profiles_{date}.json"
    print(f"Saving applicant profiles to {json_filename}...")
    with open(json_filename, "w", encoding="utf-8") as f:
        json.dump(applicants, f, indent=4)
    print("Done.")
