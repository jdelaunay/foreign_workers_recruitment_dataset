"""Regression tests for the profile coherence rules ("Régles de Cohérence_V0.xlsx").

`enforce_coherence` must produce profiles that `check_coherence` deems clean, both
for really-generated profiles and for adversarial synthetic ones.
"""
import random
from datetime import datetime

import numpy as np

import profile_generation as g


def _rand_date(lo_year=1990, hi_year=2030):
    y = random.randint(lo_year, hi_year)
    return f"{y}-{random.randint(1, 12):02d}-{random.randint(1, 28):02d}"


def _synthetic_profile():
    """A raw profile with every field filled with a plausible-or-hostile value."""
    nat = random.choice(g.COUNTRIES + ["Algeria", "Portugal", "Germany"])
    res = random.choice([nat, "France", random.choice(g.COUNTRIES)])
    titre = random.choice([
        "First-time application", None,
        "VLS-TS Travailleur salarié (CDI)", "VLS-TS Étudiant",
        "Carte de séjour Salarié", "Carte de séjour Travailleur temporaire",
        "Carte de séjour Visiteur", "Carte de séjour Vie privée et familiale",
        "Carte de séjour Talent - Salarié qualifié", "Carte Talent",
        "Carte de séjour pluriannuelle Salarié",
        "Carte de séjour pluriannuelle Vie privée et familiale",
        "Carte de résident", "Carte de résident permanent",
        "Certificat de résidence 1 an - Salarié",
        "Certificat de résidence 10 ans - Conjoint de Français",
    ])
    marital = random.choice(g.MARITAL_STATUS_OPTIONS)
    is_couple = marital in ["Married", "Civil Partnership (PACS)"]
    children = random.randint(0, 4)
    return {
        "nationality": nat,
        "dateOfBirth": _rand_date(1956, 2008),
        "placeOfBirth": "X",
        "countryOfResidence": res,
        "cityOfResidence": "X",
        "postalCodeOfResidence": "75",
        "cityOfResidenceInFrance": "X" if res == "France" else None,
        "timeInFrance": random.randint(0, 10),
        "firstEntryDate": random.choice([None, _rand_date()]),
        "continuousPresence": random.choice([True, False, None]),
        "exitsOver6Months": random.choice([True, False, None]),
        "entryVisaType": random.choice(g.ENTRY_VISA_TYPES + [None]),
        "currentlyLegal": random.choice([True, False, None]),
        "oqtfIssued": random.choice([True, False, None]),
        "residencePurpose": random.choice(g.RESIDENCE_PURPOSE_OPTIONS),
        "maritalStatus": marital,
        "spouseIsFrenchCitizen": (
            random.choice([True, False]) if is_couple else random.choice([True, False, None])
        ),
        "spouseIsEUCitizen": random.choice([True, False, None]),
        "relationDurationYears": random.choice([None, random.randint(0, 60)]),
        "dependentChildren": children,
        "childrenAges": (
            [random.randint(0, 60) for _ in range(children)]
            if children and random.random() < 0.8
            else (None if children == 0 else [random.randint(0, 60)])
        ),
        "childrenAreFrenchCitizens": random.choice([True, False]) if random.random() < 0.7 else None,
        "contributionEducationSupport": random.choice([True, False, None]),
        "familyLinksNature": random.choice(g.FAMILY_LINK_NATURE_OPTIONS + [None]),
        "familyTitleType": random.choice(g.FAMILY_MEMBER_TITLE_OPTIONS + [None]),
        "objectiveProcedure": random.choice(g.OBJECTIVE_PROCEDURE_OPTIONS),
        "currentTitreSejour": titre,
        "currentTitreSejourExpirationDate": random.choice([None, _rand_date()]),
        "currentTitreSejourIssueDate": random.choice([None, _rand_date()]),
        "numberOfTitlesObtained": random.randint(0, 6),
        "highestEducation": random.choice(list(g.EDUCATION_DISTRIBUTION)),
        "degreeRecognizedInFrance": random.choice([True, False]),
        "educationJobLink": random.choice([True, False, None]),
        "contractType": random.choice(g.CONTRACT_TYPE_OPTIONS + [None]),
        "contractDurationMonths": random.choice([None, random.randint(1, 36)]),
        "proposedSalary": random.choice([None, random.randint(5000, 90000)]),
        "highlyDemandedSector": random.choice([True, False, None]),
        "jobDepartment": random.choice(["75", None]),
        "contractStartDate": random.choice([None, _rand_date()]),
        "cityOfJob": random.choice(["Paris", None]),
        "postalCodeOfJob": random.choice(["75", None]),
    }


def test_generated_profiles_are_coherent():
    random.seed(13)
    np.random.seed(13)
    for _ in range(100):
        p = g.generate_applicant_profile()
        assert g.check_coherence(p) == [], p


def test_enforce_fixes_adversarial_profiles():
    random.seed(7)
    np.random.seed(7)
    for _ in range(10000):
        born_fr = random.random() < 0.2
        p = _synthetic_profile()
        g.enforce_coherence(p, born_in_france=born_fr)
        violations = g.check_coherence(p, born_in_france=born_fr)
        assert violations == [], (violations, p)
