"""Enumerations, weighted distributions and reference data used across the
profile-generation package.

Country proportions come from INSEE:
https://www.insee.fr/fr/statistiques/3633212#tableau-nass_radio1
"""

import allcities

YEARS_LIVING_IN_FRANCE = [i for i in range(11)]

MARITAL_STATUS_OPTIONS = [
    "Single",
    "Married",
    "Civil Partnership (PACS)",
    "Divorced",
    "Widowed",
]

# Internal labels used by the titre-de-séjour selection logic (see titles.py).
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

# Education levels that meet the Talent minimum requirement (Master's or equivalent)
EDUCATION_MASTER_OR_ABOVE = {
    "Master's (Bac+5)",
    "Doctorat / PhD (Bac+8)",
    "Grande École diploma",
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

# 2016 reform (CESEDA L433-4): after the first 1-year carte de séjour temporaire,
# renewals are issued as a multi-year "carte de séjour pluriannuelle" (2-4 years).
# Maps each eligible 1-year CST to its pluriannuelle equivalent. Excludes
# travailleur temporaire and visiteur (stay annual), stagiaire (training), and the
# Algerian regime (1968 accord — certificats de résidence, not concerned).
CARTE_PLURIANNUELLE_TYPES = {
    "Carte de séjour Salarié": "Carte de séjour pluriannuelle Salarié",
    "Carte de séjour Vie privée et familiale": "Carte de séjour pluriannuelle Vie privée et familiale",
    "Carte de séjour Entrepreneur / Profession libérale": "Carte de séjour pluriannuelle Entrepreneur / Profession libérale",
    "Carte de séjour Étudiant": "Carte de séjour pluriannuelle Étudiant",
}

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
