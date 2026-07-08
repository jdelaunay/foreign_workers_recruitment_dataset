"""Titre-de-séjour selection and related fields (type, dates, objective).

Algerian nationals are handled separately under the 1968 Franco-Algerian
agreement (certificats de résidence, no Carte Talent).
"""

import random
from datetime import datetime

import pandas as pd

from .constants import (
    CARTE_RESIDENT_TYPES,
    CARTE_SEJOUR_TYPES,
    CARTE_TALENT_SUBTYPES,
    CERTIFICAT_RESIDENCE_10ANS_TYPES,
    CERTIFICAT_RESIDENCE_1AN_TYPES,
    EDUCATION_MASTER_OR_ABOVE,
    VLS_TS_TYPES,
)
from .dates import random_date_between_months


def derive_professional_status(residence_purpose, contract_type):
    """Map the guide's motif + contract type onto the internal professional-status
    label used by the titre-de-séjour selection logic."""
    if residence_purpose == "Profession indépendante":
        return "Self-employed / Freelance"
    if residence_purpose == "Travail salarié":
        return "Employed (permanent)" if contract_type == "CDI" else "Employed (fixed-term)"
    return "Other"  # Vie privée et familiale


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
