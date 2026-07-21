"""Coherence rules (see "Régles de Cohérence_V0.xlsx").

``enforce_coherence`` rewrites a generated profile so it satisfies every rule;
``check_coherence`` returns the ids of any rule still violated (used in tests).
"""

import random
from datetime import datetime

import pandas as pd

from .constants import CARTE_PLURIANNUELLE_TYPES, EU_EEA_SWISS_COUNTRIES
from .dates import add_months, fmt_date, get_age, parse_date
from .titles import get_objective_procedure

# Every applicant targets a position, so the job block must never be entirely
# empty (J1). Individual fields may still be null where a rule requires it
# (e.g. contractDurationMonths for a CDI).
_JOB_FIELDS = (
    "contractType",
    "contractDurationMonths",
    "proposedSalary",
    "highlyDemandedSector",
    "jobDepartment",
    "contractStartDate",
    "cityOfJob",
    "postalCodeOfJob",
)

# Maximum legal validity of a titre de séjour, in months, by category.
_TITRE_MAX_MONTHS = {
    "vls_ts": 12,  # T7
    "travailleur_temporaire": 12,  # T2 (and = CDD duration, T1)
    "cst_salarie": 12,  # T3
    "carte_1an": 12,
    "visiteur": 12,
    "pluriannuelle": 48,  # T4 (carte de séjour pluriannuelle, max 4 years)
    "talent": 48,  # T4 / T6 (passeport talent)
    "resident": 120,  # T5
}


def _titre_category(titre):
    """Classify a currentTitreSejour string into a coherence category."""
    if not titre or titre == "First-time application":
        return "none"
    if "Talent" in titre:
        return "talent"
    if "pluriannuelle" in titre:
        return "pluriannuelle"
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

    # --- Living abroad (S9, S12, S13) => no French presence/status/titre -----
    if p["countryOfResidence"] != "France":
        p["timeInFrance"] = 0  # S9
        p["firstEntryDate"] = None
        p["continuousPresence"] = None
        p["exitsOver6Months"] = None
        p["currentlyLegal"] = None  # S12: not in France => no legal status
        p["oqtfIssued"] = None
        # S13: never having been to France => cannot already hold a titre.
        p["currentTitreSejour"] = "First-time application"
        p["currentTitreSejourExpirationDate"] = None
        p["currentTitreSejourIssueDate"] = None
        p["numberOfTitlesObtained"] = 0

    # --- I3: born in France => firstEntryDate has no meaning as an "entry" ----
    if born_in_france and p["firstEntryDate"] is not None:
        p["firstEntryDate"] = p["dateOfBirth"]
        # Our timeInFrance model (0-10y of recent presence) cannot express
        # lifelong presence, so continuous presence is not asserted here.
        p["continuousPresence"] = False

    # --- Family (F1, F2, F3, F4, F5, F6) -------------------------------------
    # F6: the PACS is a French civil union, only coherent for France residents.
    if (
        p["maritalStatus"] == "Civil Partnership (PACS)"
        and p["countryOfResidence"] != "France"
    ):
        p["maritalStatus"] = "Married"
    if p["maritalStatus"] == "Single":
        p["spouseIsFrenchCitizen"] = None
        p["spouseIsEUCitizen"] = None
        p["relationDurationYears"] = None
    if p["maritalStatus"] in ("Divorced", "Widowed"):
        p["relationDurationYears"] = None
    if p["relationDurationYears"] is not None and p["relationDurationYears"] >= age:
        p["relationDurationYears"] = max(0, age - 1)
    # F4: dependent children are minors (<= 18) with a 20-45 year gap to the
    # parent; too old/young a parent cannot have any dependent minor child.
    if p["dependentChildren"] and p["childrenAges"]:
        low, high = max(0, age - 45), min(18, age - 20)
        if high < low:
            p["dependentChildren"] = 0
            p["childrenAges"] = None
        else:
            p["childrenAges"] = [min(max(a, low), high) for a in p["childrenAges"]]
    if p["dependentChildren"] == 0:
        p["childrenAreFrenchCitizens"] = None
        p["childrenAges"] = None

    # --- J1: every profile must carry a job offer (never an all-null block) --
    if all(p.get(k) is None for k in _JOB_FIELDS):
        p["contractType"] = "CDI"
        p["proposedSalary"] = 35000.0
        p["highlyDemandedSector"] = False
        p["jobDepartment"] = "75"
        p["cityOfJob"] = "Paris"
        p["postalCodeOfJob"] = "75"
        p["contractStartDate"] = fmt_date(today)

    # --- Contract (C1, C2, C5) -----------------------------------------------
    if p["contractType"] == "CDI":
        p["contractDurationMonths"] = None  # C1
    if p["contractType"] == "CDD" and not p["contractDurationMonths"]:
        p["contractDurationMonths"] = random.randint(1, 24)  # C2
    if p["proposedSalary"] is not None:
        p["proposedSalary"] = max(21876.40, p["proposedSalary"])  # C5

    # --- Identity: EU nationals (I2, B2, T16) --------------------------------
    is_eu = p["nationality"] in EU_EEA_SWISS_COUNTRIES
    if is_eu:
        p["oqtfIssued"] = None  # I2
        # T16: free movement => no re-entry ban tied to a 6-month absence.
        p["exitsOver6Months"] = None
        if _titre_category(p["currentTitreSejour"]) != "none":  # B2
            p["currentTitreSejour"] = None
            p["currentTitreSejourExpirationDate"] = None
            p["currentTitreSejourIssueDate"] = None
            p["numberOfTitlesObtained"] = 0
        if p["countryOfResidence"] == "France":
            p["currentlyLegal"] = True

    # --- Identity: Algerian nationals (I1) -----------------------------------
    if p["nationality"] == "Algeria":
        titre = p["currentTitreSejour"]
        if titre and not titre.startswith("Certificat") and titre != "First-time application":
            p["currentTitreSejour"] = "Certificat de résidence 1 an - Salarié"

    cat = _titre_category(p["currentTitreSejour"])
    # objectiveProcedure (objectif_demarche) is no longer an output field, but
    # the titre/legal-status rules below still need it to stay internally
    # consistent, so derive it here rather than reading it off the profile.
    obj = (
        "First-time application"
        if is_eu
        else get_objective_procedure(p["currentTitreSejour"], p["currentlyLegal"])
    )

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
            # Keep the Franco-Algerian regime (I1): Algerians move to the
            # salarié certificat, everyone else to the CST salarié.
            p["currentTitreSejour"] = (
                "Certificat de résidence 1 an - Salarié"
                if p["nationality"] == "Algeria"
                else "Carte de séjour Salarié"
            )
            cat = "cst_salarie"

    # --- Séjour status / objective (S1, S3, S11, S6, S4, S2, S5) -------------
    if obj == "First-time application" and cat not in ("none", "vls_ts"):  # S1
        _clear_titre()
        p["numberOfTitlesObtained"] = 0
    if obj == "Change of status" and cat == "none":  # S3
        obj = "First-time application"
    if cat == "resident" and obj == "Change of status":  # S11
        obj = "Renewal"
    if cat == "visiteur" and obj == "Change of status":  # S6
        obj = "Renewal"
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

    # --- CST -> carte pluriannuelle after the first renewal (P1) --------------
    # 2016 reform: past ~2 years in France the first 1-year CST has been renewed,
    # so an eligible motif holds a multi-year card rather than another CST.
    if (
        p["timeInFrance"] > 2
        and p["currentTitreSejour"] in CARTE_PLURIANNUELLE_TYPES
    ):
        p["currentTitreSejour"] = CARTE_PLURIANNUELLE_TYPES[p["currentTitreSejour"]]
        cat = "pluriannuelle"

    # --- Presence prerequisites (S8, T11, T12) -------------------------------
    if (
        obj in ("Renewal", "Regularization")
        and p["countryOfResidence"] == "France"
        and p["timeInFrance"] == 0
    ):
        p["timeInFrance"] = 1  # S8
    if cat == "resident" and p["countryOfResidence"] == "France" and p["timeInFrance"] < 5:
        p["timeInFrance"] = 5  # T11
    # T12: the general carte pluriannuelle needs 1 prior year of regular stay.
    # The Passeport Talent is exempt - it can be a first titre, even from abroad.
    if (
        cat == "pluriannuelle"
        and p["countryOfResidence"] == "France"
        and p["timeInFrance"] < 1
    ):
        p["timeInFrance"] = 1  # T12

    # --- Continuous presence vs exits (S10) ----------------------------------
    if p["exitsOver6Months"] and p["continuousPresence"]:
        p["continuousPresence"] = False

    # --- firstEntryDate coherence (T13, T15, presence) -----------------------
    if p["firstEntryDate"] and parse_date(p["firstEntryDate"]) > today:
        p["firstEntryDate"] = fmt_date(today)  # T13
    if p["countryOfResidence"] == "France" and not born_in_france and (
        p["continuousPresence"] or (p["timeInFrance"] > 0 and p["firstEntryDate"] is None)
    ):
        # T15: if continuous, timeInFrance must match firstEntryDate exactly.
        p["firstEntryDate"] = fmt_date(today - pd.Timedelta(days=p["timeInFrance"] * 365))

    # --- Titre dates (T1-T9, T14) --------------------------------------------
    if cat == "none":
        p["currentTitreSejourIssueDate"] = None
        p["currentTitreSejourExpirationDate"] = None
    else:
        cap_months = _TITRE_MAX_MONTHS[cat]
        first_entry = parse_date(p["firstEntryDate"])

        # Issue date: in the past (T9), on/after the first entry (T14).
        issue = parse_date(p["currentTitreSejourIssueDate"])
        if issue is None or issue > today:
            issue = today - pd.Timedelta(days=random.randint(30, int(cap_months * 30.44)))
        if first_entry and issue < first_entry:
            issue = min(first_entry + pd.Timedelta(days=random.randint(0, 60)), today)

        # Expiration date within the legal cap (T1-T7) and after issue (T8).
        max_exp = add_months(issue, cap_months)
        if cat == "travailleur_temporaire" and p["contractStartDate"] and p["contractDurationMonths"]:
            # T1: expiration = contract start + CDD duration (bounded by the cap).
            exp = add_months(parse_date(p["contractStartDate"]), p["contractDurationMonths"])
        elif random.random() < 0.9:
            exp = today + pd.Timedelta(days=random.randint(15, 180))  # about to expire
        else:
            exp = issue + pd.Timedelta(
                days=random.randint(int(cap_months * 30.44 * 0.5), int(cap_months * 30.44))
            )
        exp = min(exp, max_exp)
        if exp <= issue:
            exp = issue + pd.Timedelta(days=30)

        p["currentTitreSejourIssueDate"] = fmt_date(issue)
        p["currentTitreSejourExpirationDate"] = fmt_date(exp)

    # --- Contract start date (T10, C7) ---------------------------------------
    if p["contractStartDate"]:
        if (
            obj == "Renewal"
            and p["currentTitreSejourExpirationDate"]
            and parse_date(p["contractStartDate"])
            > parse_date(p["currentTitreSejourExpirationDate"])
        ):
            p["contractStartDate"] = p["currentTitreSejourExpirationDate"]  # T10
        if (
            p["firstEntryDate"]
            and parse_date(p["contractStartDate"]) < parse_date(p["firstEntryDate"])
        ):
            p["contractStartDate"] = p["firstEntryDate"]  # C7

    # --- Legal status vs active titre (S7) -----------------------------------
    if (
        p["currentlyLegal"] is False
        and cat != "none"
        and p["oqtfIssued"] is not True
        and p["currentTitreSejourExpirationDate"]
        and parse_date(p["currentTitreSejourExpirationDate"]) > today
    ):
        p["currentlyLegal"] = True

    # --- OQTF block (B1) - overrides the objective ---------------------------
    if p["oqtfIssued"] is True:
        p["currentlyLegal"] = False
        _clear_titre()

    # --- T17: settled >= 1 year and legal => entry visa no longer required ---
    if p["timeInFrance"] >= 1 and p["currentlyLegal"] is True:
        p["entryVisaType"] = None

    # --- D1: a French degree requires time spent in France -------------------
    if p["degreeObtainedInFrance"] and p["timeInFrance"] < 1:
        p["degreeObtainedInFrance"] = False

    return p


def check_coherence(p, born_in_france=False):
    """Return the ids of coherence rules the profile violates (empty == coherent)."""
    v = []
    today = datetime.now()
    age = get_age(p["dateOfBirth"])
    cat = _titre_category(p["currentTitreSejour"])
    is_eu = p["nationality"] in EU_EEA_SWISS_COUNTRIES
    issue = parse_date(p["currentTitreSejourIssueDate"])
    exp = parse_date(p["currentTitreSejourExpirationDate"])
    first_entry = parse_date(p["firstEntryDate"])
    start = parse_date(p["contractStartDate"])
    active_titre = cat != "none" and exp is not None and exp > today

    # Temporal
    if issue and exp and cat in _TITRE_MAX_MONTHS:
        if (exp - issue).days > _TITRE_MAX_MONTHS[cat] * 30.44 + 1:
            v.append("T2-7")
    if issue and exp and exp < issue:
        v.append("T8")
    if issue and issue > today:
        v.append("T9")
    if cat == "resident" and p["countryOfResidence"] == "France" and p["timeInFrance"] < 5:
        v.append("T11")
    if cat == "pluriannuelle" and p["countryOfResidence"] == "France" and p["timeInFrance"] < 1:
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
    if is_eu and p["exitsOver6Months"] is not None:
        v.append("T16")
    if p["timeInFrance"] >= 1 and p["currentlyLegal"] is True and p["entryVisaType"] is not None:
        v.append("T17")

    # Séjour status
    if p["currentlyLegal"] is False and active_titre and p["oqtfIssued"] is not True:
        v.append("S7")
    if p["countryOfResidence"] != "France" and p["timeInFrance"] > 0:
        v.append("S9")
    if p["exitsOver6Months"] and p["continuousPresence"]:
        v.append("S10")
    if p["countryOfResidence"] != "France" and p["currentlyLegal"] is not None:
        v.append("S12")
    if p["countryOfResidence"] != "France" and cat != "none":
        v.append("S13")

    # Identity
    if p["nationality"] == "Algeria" and cat in ("talent", "resident", "cst_salarie") and (
        p["currentTitreSejour"] or ""
    ).count("Certificat") == 0:
        v.append("I1")
    if is_eu and p["oqtfIssued"] is True:
        v.append("I2")
    if born_in_france and first_entry and p["firstEntryDate"] != p["dateOfBirth"]:
        v.append("I3")
    if p["degreeObtainedInFrance"] and p["timeInFrance"] < 1:
        v.append("D1")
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

    # Job offer (J1): the job block must never be entirely null.
    if all(p.get(k) is None for k in _JOB_FIELDS):
        v.append("J1")

    # Family
    if p["maritalStatus"] == "Single" and p["spouseIsFrenchCitizen"] is not None:
        v.append("F1")
    if p["dependentChildren"] == 0 and (
        p["childrenAreFrenchCitizens"] is not None or p["childrenAges"] is not None
    ):
        v.append("F2")
    if p["relationDurationYears"] is not None and p["relationDurationYears"] >= age:
        v.append("F3")
    if p["childrenAges"] and any(
        a > 18 or not (age - 45 <= a <= age - 20) for a in p["childrenAges"]
    ):
        v.append("F4")
    if p["maritalStatus"] in ("Divorced", "Widowed") and p["relationDurationYears"] is not None:
        v.append("F5")
    if (
        p["maritalStatus"] == "Civil Partnership (PACS)"
        and p["countryOfResidence"] != "France"
    ):
        v.append("F6")

    # Pluriannuelle (P1): after ~2 years an eligible motif is renewed as a
    # multi-year card, not another 1-year carte de séjour temporaire.
    if (
        p["timeInFrance"] > 2
        and p["countryOfResidence"] == "France"
        and p["currentTitreSejour"] in CARTE_PLURIANNUELLE_TYPES
    ):
        v.append("P1")

    # Blocage: an OQTF forces illegal status and clears the current titre.
    if p["oqtfIssued"] is True and (p["currentlyLegal"] is not False or active_titre):
        v.append("B1")

    return v
