from agent.resident_agent import agent
from agent.chroma_client import chroma_client as _chroma_client
import json
import os
from tqdm import tqdm
import sys
import re
from checking.citations import verify_citations, annotate_citations, _get_chroma_collections

USER_PROMPT = """You are a French immigration law consultant. I am an HR in a firm based in {cityOfJob}, {postalCodeOfJob}, France.
            From the applicant's profile, recommend the adequate permit type.
            Focus on finding relevant legal texts, case law, and official guidelines and processes related to residence permits in France, using the tools at your disposition. Always provide detailed reasoning for your conclusions and cite specific articles or cases you find.
            As soon as you have enough information, provide a comprehensive analysis of the applicant's eligibility for residence permits, the legal requirements, and the administrative procedures they should follow.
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
            1. **Find Legal Requirements**
            - First, check if the applicant is a UE/EEE/Swiss citizen or not, and the implications for residence permits
            - Second, if applicable, check bilateral agreements France-{nationality} (only once in the reasoning process).
            - Then, search information for articles relevant to residence permits for the applicant's profile in CESEDA.
            - Be careful with the "métier en tension" status, as it can change the requirements and procedures significantly.
            - Find salary thresholds for work permits (Code du Travail) and carte Talent (CESEDA).
            - Which permit types qualify? (salarié, carte Talent, etc.)
            - Then, check the procedures and requirements on Service-Public.
            - Search for Prefecture-specific procedures based on the job location.

            2. **Write the procedure and recommendations**
            - Based on all the above, write a clear recommendation for the applicant's best course of action, including any risks or alternative options.
            Write first the recommendation, then the detailed procedure with all the steps to follow, and the documents needed for each step. Always provide detailed reasoning and cite specific legal texts or official guidelines you find in the datasets to support your recommendations.
            Use internal reasoning to determine the recommendation, but output only the final JSON result without exposing intermediate reasoning
            Cite the specific articles, legal texts, or official guidelines you find in the datasets to support your recommendations.
            Your answer should be parsed in a json format following the output format I'll give you, and written in French. Steps numbers should be consistent between the step_by_step_procedure, the documents_by_step and the legal_citations_by_step, to clearly see which documents and legal citations correspond to which step of the procedure.
            Return only valid JSON in French:
            """
OUTPUT_FORMAT = """
    ```json
    {{
        "general_recommendation": "<type of permit recommended>",
        "justification": "<justification for the recommendation, no legal citations here, just the reasoning>",
        "legal_citations": ["<citation1>", "<citation2>"],
        "step_by_step_procedure": ["<step1>", "<step2>"],
        "documents_by_step": {{
            "step1": ["<doc1>", "<doc2>"],
            "step2": ["<doc1>", "<doc2>"],
        }},
        "legal_citations_by_step": {{
            "step1": ["<citation1>", "<citation2>"],
            "step2": ["<citation1>", "<citation2>"],
        }}
    }}
    ```

    Quality controls:
    - Verify all articles cited actually exist in your knowledge base
    - Check bilateral agreement applies to the specific nationality
    - Confirm salary meets both Code du Travail AND CESEDA thresholds if applicable
    - Ensure step numbers align across all three step-related fields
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
            citation_check = verify_citations(response_json, _chroma_client, chroma_collections)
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
