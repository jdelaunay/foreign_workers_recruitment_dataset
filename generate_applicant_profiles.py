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
    "Employed (full-time)",
    "Employed (part-time)",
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
    city = random.choices(
        list(cities),
        weights=[c.population for c in cities],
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


def get_marital_status():
    return random.choice(MARITAL_STATUS_OPTIONS)


def get_current_titre_sejour(country_of_residence):
    options = TITRE_SEJOUR_OPTIONS.copy()
    options.remove("First-time application")
    if country_of_residence == "France":
        return random.choice(options)
    else:
        return "First-time application"


def get_expiration_date(current_titre_sejour):
    if current_titre_sejour == "First-time application":
        return None
    else:
        return random_date_from_today()


def generate_applicant_profile():
    nationality = get_nationality()
    country_of_residence = get_country_of_residence(nationality)
    place_of_birth, postal_code_of_birth = get_place_of_birth(
        nationality, country_of_residence
    )
    marital_status = get_marital_status()
    current_titre_sejour = get_current_titre_sejour(country_of_residence)
    professional_status = random.choices(
        PROFESSIONAL_STATUS_OPTIONS,
        weights=[
            (
                75
                if status == "Employed (full-time)"
                else 25 / (len(PROFESSIONAL_STATUS_OPTIONS) - 1)
            )
            for status in PROFESSIONAL_STATUS_OPTIONS
        ],
        k=1,
    )[0]
    city_of_residence, postal_code_of_residence = get_random_city_from_country(
        country_of_residence
    )
    city_of_job, postal_code_of_job = get_random_city_from_country("France")

    spouse_is_french = (
        random.choice([True, False])
        if marital_status in ["Married", "Civil Partnership (PACS)"]
        else None
    )
    dependent_children = random.randint(0, 4)
    children_are_french = (
        (True if spouse_is_french else random.random() < 0.05)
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
        "timeInFrance": (
            random.choice(YEARS_LIVING_IN_FRANCE)
            if country_of_residence == "France"
            else 0
        ),
        "maritalStatus": marital_status,
        "spouseIsFrenchCitizen": spouse_is_french,
        "dependentChildren": dependent_children,
        "childrenAreFrenchCitizens": children_are_french,
        "highestEducation": get_education_level(),
        "diplomaObtainedInFrance": random.choices([True, False], weights=[30, 70], k=1)[
            0
        ],
        "professionalStatus": professional_status,
        "offeredJobDuration": (
            random.choice(["<1 year", "1 year", "2 years", ">2 years"])
            if professional_status != "Employed (full-time)"
            else None
        ),
        "highlyDemandedSector": random.choice([True, False]),
        "currentTitreSejour": current_titre_sejour,
        "currentTitreSejourExpirationDate": get_expiration_date(current_titre_sejour),
        "proposedSalary": max(21876.40, int(stats.skewnorm.rvs(a=3) * 15000 + 35000)),
        "cityOfJob": city_of_job,
        "postalCodeOfJob": postal_code_of_job,
        # "fullTimeJobOffer": random.choices([True, False], weights=[90, 10], k=1)[0] if ,
    }
    return profile


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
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
