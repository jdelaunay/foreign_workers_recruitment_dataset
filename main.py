from agent.resident_agent import get_agent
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

USER_PROMPT = """
You are a French immigration law consultant. I am an HR manager at a firm in {cityOfJob}, {postalCodeOfJob}, France.
From the applicant's profile, recommend the appropriate residence permit type using available tools to find relevant legal texts and official eligibility guidelines. Cite specific articles. If no authoritative citation exists, state "legal uncertainty" instead of recommending.
**Legal sources (priority order):**
1. Bilateral agreements
2. CESEDA
3. Code du Travail
4. Service-Public
 
**Critical rules:**
- **EU/EEA/Swiss citizens**: Check free movement rights first
- **Algerians**: Apply Franco-Algerian Agreement (1968) for all substantive rules; CESEDA only for procedural gaps. NOT eligible for CESEDA permit types.
- **Métier en tension**: Verify shortage occupation status — significantly affects eligibility
 
**Tasks:**
1. Check EU/EEA/Swiss status → bilateral agreement France-{nationality} → CESEDA eligibility articles
2. Verify métier en tension status
3. Find salary thresholds (Code du Travail / CESEDA carte Talent)
4. Determine qualifying permit type(s) and required documents (Service-Public / CESEDA)
5. Recommend the most appropriate permit with legal justification and document list
 
Reason internally. Output only the final result as valid JSON in French, matching the provided output format.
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
    - Verify all articles cited actually exist in your knowledge base, cite the exact article number and collection (CESEDA, Code du Travail, etc.). It's in the type FXXXX for Service-Public, and in the format L.123-45 (L or R or D) for Code du Travail and CESEDA. Only one article per line.
    - Never recommend a permit without legal citation (article and collection) to support it
    - Always give exact tax amounts and payment procedures for the recommended permit type, citing the relevant legal articles.
    - For proof of address, always give the recentness requirement.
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
            - **Degree Obtained in France:** {degreeRecognizedInFrance}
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
    # os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    file = sys.argv[1]
    config_file = sys.argv[2]
    with open(config_file) as f:
        config = json.load(f)
    print(f"Loading applicant profiles from {file}...")
    with open(file) as f:
        applicant_profiles = json.load(f)

    # Load existing results if the file exists
    os.makedirs("results", exist_ok=True)
    output_file = f"results/{config_file.split('/')[1].split('.')[0]}_final_output_annotated_profiles.json"
    existing_results = []
    processed_profiles = set()
    chroma_collections = _get_chroma_collections(_chroma_client)
    rerun_limit = 0

    len_existing = 0
    k = 0
    while len_existing < len(applicant_profiles) and rerun_limit < 3:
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
                len_existing = len(existing_results)
                print(f"Loaded {len_existing} existing results from {output_file}.")
        else:
            all_results = []
            print(f"No existing results found. Starting fresh.")

        for profile in tqdm(applicant_profiles, desc="Processing applicant profiles"):
            # Check if profile already exists
            profile_key = json.dumps(profile, sort_keys=True)
            if profile_key in processed_profiles:
                print(f"\nSkipping already processed profile: {profile}")
                continue

            print(
                f"\nProcessing profile {len_existing + 1}: {profile}, {type(profile)}, {profile.keys()}"
            )
            user_prompt = format_user_prompt(profile)
            agent = get_agent(**config)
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
                len_existing = len(all_results)
                # Save results after each profile is processed
                with open(output_file, "w+", encoding="utf-8") as out_f:
                    json.dump(all_results, out_f, ensure_ascii=False, indent=4)

            except json.JSONDecodeError as e:
                print(f"Error processing profile: {e}")
                continue
        rerun_limit += 1
        print(
            f"Rerun limit: {rerun_limit}, processed {len_existing} out of {len(applicant_profiles)} profiles."
        )

        # k += 1
        # if k == 1:  # Process only the first seven NEW profiles for testing
        #     break
