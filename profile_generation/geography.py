"""Nationality, country of residence, cities and place of birth sampling."""

import random

import pycountry

from .constants import CITIES, COUNTRIES, COUNTRIES_PROPORTIONS


def get_nationality():
    return random.choices(
        COUNTRIES,
        weights=[COUNTRIES_PROPORTIONS[country] for country in COUNTRIES],
        k=1,
    )[0]


def get_country_of_residence(nationality):
    # 70 % of applicants already reside in France; the remaining 30 % is split
    # evenly between a random foreign country and the applicant's own country.
    country_of_residence_random = random.random()
    if country_of_residence_random < 0.70:
        return "France"
    if country_of_residence_random < 0.85:
        return random.choice(COUNTRIES)
    return nationality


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
