from agent.resident_agent import agent
from agent.chroma_client import chroma_client as _chroma_client
import json
import os
from tqdm import tqdm
import sys
import re
from checking.citations import (
    verify_citations,
    annotate_citations,
    _get_chroma_collections,
)

USER_PROMPT = """You are a French immigration law consultant. I am an HR in a firm based in {cityOfJob}, {postalCodeOfJob}, France.
            From the applicant's profile, recommend the adequate permit type.
            Focus on finding relevant legal texts and official guidelines related to residence permit ELIGIBILITY in France, using the tools at your disposition. Always provide detailed reasoning for your conclusions and cite specific articles or cases you find.
            As soon as you have enough information, provide a recommendation of the appropriate permit type with its legal basis and required documents.
            If no authoritative legal citation is found for a recommendation, do not recommend the permit and indicate legal uncertainty.
            Use only these legal sources in order of priority:
            1. Bilateral agreements
            2. CESEDA
            3. Code du Travail
            4. Service-Public
            5. Prefecture guidance

            Critical rules:
            - **EU/EEA/Swiss**: Check free movement rights first
            - **Algerians**: Apply Franco-Algerian Agreement ONLY - they are NOT eligible for CESEDA permits
            - **No legal citation = No recommendation**: State "legal uncertainty" if no authoritative source found
            - **Métier en tension**: Verify occupation shortage status - changes requirements significantly

            
            ## YOUR TASKS
            1. **Find Legal Requirements for Permit Eligibility**
            - First, check if the applicant is a UE/EEE/Swiss citizen or not, and the implications for residence permits
            - Second, if applicable, check bilateral agreements France-{nationality} (only once in the reasoning process).
            - Then, search information for articles relevant to residence permit ELIGIBILITY for the applicant's profile in CESEDA.
            - Be careful with the "métier en tension" status, as it can change the permit eligibility.
            - Find salary thresholds for work permits (Code du Travail) and carte Talent (CESEDA).
            - Determine which permit type(s) the applicant qualifies for (salarié, carte Talent, etc.)
            - Identify the list of required documents for the recommended permit type from Service-Public or Prefecture guidance.

            2. **Write the recommendation**
            - Based on eligibility criteria, recommend the most appropriate permit type for the applicant.
            - Provide justification explaining why this permit fits the applicant's profile.
            - List all required documents for this permit type.
            - Cite the specific legal articles that establish eligibility and requirements.
            
            Use internal reasoning to determine the recommendation, but output only the final JSON result without exposing intermediate reasoning.
            Your answer should be parsed in a json format following the output format I'll give you, and written in French.
            Return only valid JSON in French:
            """

OUTPUT_FORMAT = """
    ```json
        {{
            "general_recommendation": "<type of permit recommended>",
            "justification": "<detailed justification for the recommendation, explaining why this permit type is appropriate for the applicant's profile. No legal citations here, only the reasoning.>",
            "required_documents": ["<doc1>", "<doc2>", "<doc3>"],
            "legal_citations": ["<citation1>", "<citation2>", "<citation3>"]
        }}
    ```

    Quality controls:
    - Verify all articles cited actually exist in your knowledge base, cite the exact article number and collection (CESEDA, Code du Travail, etc.). It's in the type FXXXX for Service-Public, and in the format L.123-45 (L or R or D) for Code du Travail and CESEDA.
    - Check bilateral agreement applies to the specific nationality
    - Confirm salary meets both Code du Travail AND CESEDA thresholds if applicable
    - Include département-specific requirements from Prefecture guidance
    - Never recommend a permit without legal citation (article and collection) to support it
    - Never assume Algerian nationals follow CESEDA rules
"""


applicant_profile = """## Applicant Profile
            - **Date of Birth:** {dateOfBirth}
            - **Nationality:** {nationality}
            - **Country of Residence:** {countryOfResidence}
            - **Place of Birth:** {placeOfBirth}
            - **Duration in France:** {timeInFrance} years
            - **Marital Status:** {maritalStatus}
            - **Spouse is a French Citizen:** {spouseIsFrenchCitizen}
            - **Number of Dependent Children:** {dependentChildren}
            - **Children are French Citizens:** {childrenAreFrenchCitizens}
            - **Highest Education:** {highestEducation}
            - **Degree Recognized in France:** {degreeRecognizedInFrance}
            - **Professional Status:** {professionalStatus}
            - **Offered Job Duration:** {offeredJobDuration}
            - **Date of beginning of the offered job:** {contractStartDate}
            - **Métier en tension:** {highlyDemandedSector}
            - **Proposed Annual Salary (gross):** {proposedSalary}
            - **Current Permit:** {currentTitreSejour}
            - **Current Permit Expiration Date:** {currentTitreSejourExpirationDate}
"""
USER_PROMPT += OUTPUT_FORMAT + applicant_profile


def clean_json_response(response_str):
    """Clean and normalize JSON response string for parsing."""
    try:
        return json.loads(response_str)
    except json.JSONDecodeError:
        pass
    response_str = response_str.replace("\n", "")
    response_str = response_str.replace("```json", "")
    response_str = response_str.replace("```", "")
    response_str = re.sub(r" +", " ", response_str)
    response_str = re.sub(r'\s+([{}"])\s*', r"\1", response_str)
    response_str = response_str.replace(", ]", "]")
    response_str = re.sub(r",\s*}", "}", response_str)

    response_str = response_str.strip()
    if response_str.endswith(","):
        response_str = response_str[:-1]
    print("Cleaned response string:", response_str)
    return json.loads(response_str)


def format_user_prompt(data):
    return USER_PROMPT.format(**data)


if __name__ == "__main__":
    file = sys.argv[1]
    print(f"Loading applicant profiles from {file}...")
    with open(file) as f:
        applicant_profiles = json.load(f)

    # Load existing results if the file exists
    os.makedirs("results", exist_ok=True)
    output_file = "results/output_all_profiles.json"
    existing_results = []
    processed_profiles = set()

    if os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as out_f:
            existing_results = json.load(out_f)
            # Create a set of already processed profiles for quick lookup
            # Assuming profile has a unique identifier - adjust the key as needed
            for result in existing_results:
                # Convert profile dict to a hashable format (JSON string)
                profile_key = json.dumps(result["profile"], sort_keys=True)
                processed_profiles.add(profile_key)

    all_results = existing_results.copy()
    chroma_collections = _get_chroma_collections(_chroma_client)
    k = 0

    for profile in tqdm(applicant_profiles, desc="Processing applicant profiles"):
        # Check if profile already exists
        profile_key = json.dumps(profile, sort_keys=True)
        if profile_key in processed_profiles:
            print(f"\nSkipping already processed profile: {profile}")
            continue

        print(f"\nProcessing profile: {profile}, {type(profile)}, {profile.keys()}")
        user_prompt = format_user_prompt(profile)
        response = agent.run(user_prompt)
        print("Response:")
        print(response)

        try:
            response_json = clean_json_response(response)
            print("Parsed JSON response:", response_json)
            citation_check = verify_citations(
                response_json, _chroma_client, chroma_collections
            )
            missing = [c for c, v in citation_check.items() if v["found"] is False]
            if missing:
                print(
                    f"WARNING: {len(missing)} citation(s) not found in database: {missing}"
                )
            print("Citation verification results:", citation_check)
            response_json = annotate_citations(response_json, citation_check)
            output_data = {
                "profile": profile,
                "response": response_json,
            }
            all_results.append(output_data)
            processed_profiles.add(profile_key)
            # Save results after each profile is processed
            with open(output_file, "w", encoding="utf-8") as out_f:
                json.dump(all_results, out_f, ensure_ascii=False, indent=4)

        except json.JSONDecodeError as e:
            print(f"Error processing profile: {e}")
            continue

        # k += 1
        # if k == 1:  # Process only the first seven NEW profiles for testing
        #     break
