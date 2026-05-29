import numpy as np
import pandas as pd
import json
import random
import os
from datetime import datetime
from utils import plot_functions
from tqdm import tqdm
from scipy import stats
import allcities
import pycountry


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

RENEWAL_OPTIONS = ["First-time application", "Renewal", "Change of status", "Other"]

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
        filtered_cities = filter_cities_by_country(nationality)
    else:
        filtered_cities = filter_cities_by_country(country_of_residence)
    random_city = get_random_city(filtered_cities)
    return random_city.split(",")[0], random_city.split(",")[1].strip()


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


# Probability that a foreign degree is recognized in France, by education level.
# Vocational/short-cycle diplomas are harder to get recognized; doctoral-level
# degrees benefit from international equivalence frameworks (Bologna, etc.).
_DEGREE_RECOGNITION_WEIGHT = {
    "No diploma": 0,
    "CAP / BEP": 0.10,
    "Baccalauréat / High School Diploma": 0.30,
    "BTS / DUT (Bac+2)": 0.35,
    "Licence / Bachelor's (Bac+3)": 0.50,
    "Master's (Bac+5)": 0.75,
    "Doctorat / PhD (Bac+8)": 1.0,
    "Grande École diploma": 0.70,
    "Other": 0.25,
}


def _degree_recognized_in_france(education: str) -> bool:
    p = _DEGREE_RECOGNITION_WEIGHT.get(education, 0.30)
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


def generate_applicant_profile():
    nationality = get_nationality()
    country_of_residence = get_country_of_residence(nationality)
    place_of_birth, postal_code_of_birth = get_place_of_birth(
        nationality, country_of_residence
    )
    marital_status = get_marital_status()
    professional_status = random.choices(
        PROFESSIONAL_STATUS_OPTIONS,
        weights=[
            (
                75
                if status == "Employed (permanent)"
                else 25 / (len(PROFESSIONAL_STATUS_OPTIONS) - 1)
            )
            for status in PROFESSIONAL_STATUS_OPTIONS
        ],
        k=1,
    )[0]
    spouse_is_french = (
        random.choice([True, False])
        if marital_status in ["Married", "Civil Partnership (PACS)"]
        else None
    )
    education = get_education_level()
    time_in_france = (
        random.choice(YEARS_LIVING_IN_FRANCE) if country_of_residence == "France" else 0
    )
    current_titre_sejour = get_current_titre_sejour(
        nationality,
        country_of_residence,
        professional_status,
        marital_status,
        spouse_is_french,
        education,
        time_in_france,
    )
    city_of_residence, postal_code_of_residence = get_random_city_from_country(
        country_of_residence
    )
    city_of_job, postal_code_of_job = get_random_city_from_country("France")
    dependent_children = random.randint(0, 4)
    children_are_french = (
        (random.random() < 0.95 if spouse_is_french else random.random() < 0.05)
        if dependent_children > 0
        else None
    )

    profile = {
        "dateOfBirth": random_birth_date(),
        "nationality": nationality,
        "placeOfBirth": place_of_birth,
        "postalCodeOfBirth": postal_code_of_birth,
        "countryOfResidence": country_of_residence,
        "cityOfResidence": city_of_residence,
        "postalCodeOfResidence": postal_code_of_residence,
        "timeInFrance": time_in_france,
        "maritalStatus": marital_status,
        "spouseIsFrenchCitizen": spouse_is_french,
        "dependentChildren": dependent_children,
        "childrenAreFrenchCitizens": children_are_french,
        "highestEducation": education,
        "degreeRecognizedInFrance": _degree_recognized_in_france(education),
        "professionalStatus": professional_status,
        "offeredJobDuration": (
            random.choice(["<1 year", "1 year", "2 years", ">2 years"])
            if professional_status != "Employed (permanent)"
            else None
        ),
        "highlyDemandedSector": random.choice([True, False]),
        "currentTitreSejour": current_titre_sejour,
        "currentTitreSejourExpirationDate": get_expiration_date(current_titre_sejour),
        "proposedSalary": max(21876.40, int(stats.skewnorm.rvs(a=3) * 15000 + 35000)),
        "innovativeCompany": random.choices([True, False], weights=[20, 80], k=1)[0],
        "cityOfJob": city_of_job,
        "postalCodeOfJob": postal_code_of_job,
        "contractStartDate": random_date_between_months(1, 6),
        # "fullTimeJobOffer": random.choices([True, False], weights=[90, 10], k=1)[0] if ,
    }
    return profile


if __name__ == "__main__":
    random.seed(13)
    np.random.seed(13)
    applicants = [
        generate_applicant_profile()
        for _ in tqdm(range(100), desc="Generating applicant profiles")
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
