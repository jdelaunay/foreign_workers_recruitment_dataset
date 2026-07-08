"""Assemble a single synthetic applicant profile from the domain modules.

The field set follows "GUIDE COMPLET - CHAMPS OBLIGATOIRES" and every profile
is run through :func:`enforce_coherence` before being returned.
"""

import random

from scipy import stats

from .coherence import enforce_coherence
from .constants import (
    CONTRACT_TYPE_OPTIONS,
    FAMILY_LINK_NATURE_OPTIONS,
    FAMILY_MEMBER_TITLE_OPTIONS,
    RESIDENCE_PURPOSE_OPTIONS,
    RESIDENCE_PURPOSE_WEIGHTS,
    YEARS_LIVING_IN_FRANCE,
)
from .dates import get_age, random_birth_date, random_date_between_months
from .education import degree_obtained_in_france, get_education_level
from .family import get_children_ages, get_marital_status
from .geography import (
    get_country_of_residence,
    get_nationality,
    get_place_of_birth,
    get_random_city_from_country,
)
from .presence import get_entry_visa_type, get_first_entry_date
from .titles import (
    derive_professional_status,
    get_current_titre_sejour,
    get_expiration_date,
    get_issue_date,
    get_number_of_titles_obtained,
    get_objective_procedure,
)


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
        "degreeRecognizedInFrance": degree_obtained_in_france(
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
