from agent.resident_agent import agent
import json
import os
from tqdm import tqdm
import sys

USER_PROMPT = """You are a French immigration law consultant. I am an HR in a firm based in {cityOfJob}, {postalCodeOfJob}, France.
            From the applicant's profile, recommend the permit type with the highest legal eligibility and strongest approval likelihood, prioritizing long validity and reduced employer administrative burden. Use the following source hierarchy: Bilateral agreements, CESEDA, Code du Travail, Service-Public, Prefecture guidance.
            Focus on finding relevant legal texts, case law, and official guidelines and processes related to residence permits in France, using the tools at your disposition for exploring the CESEDA, Bilateral Agreements, Code du Travail and Service-Public databases. Always provide detailed reasoning for your conclusions and cite specific articles or cases you find.
            As soon as you have enough information, provide a comprehensive analysis of the applicant's eligibility for residence permits, the legal requirements, and the administrative procedures they should follow.
            If the information is not found in the datasets, say 'L'information n'est pas disponible dans les ensembles de données.'
            If no authoritative legal citation is found for a recommendation, do not recommend the permit and indicate legal uncertainty.”

            
            ## Applicant Profile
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
            - **Diploma Obtained in France:** {diplomaObtainedInFrance}
            - **Professional Status:** {professionalStatus}
            - **Offered Job Duration:** {offeredJobDuration}
            - **Date of beginning of the offered job:** {contractStartDate}
            - **Métier en tension:** {highlyDemandedSector}
            - **Proposed Annual Salary (gross):** {proposedSalary}
            - **Current Permit:** {currentTitreSejour}
            - **Current Permit Expiration Date:** {currentTitreSejourExpirationDate}
            
            ## YOUR TASKS
            1. **Find Legal Requirements**
            - First, check if the applicant is a UE/EEE/Swiss citizen or not, and the implications for residence permits
            - Second, if applicable, check bilateral agreements France-{nationality} (only once in the reasoning process)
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
    """
USER_PROMPT += OUTPUT_FORMAT


def format_user_prompt(data):
    return USER_PROMPT.format(**data)


if __name__ == "__main__":
    file = sys.argv[1]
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
    k = 0

    for profile in tqdm(applicant_profiles, desc="Processing applicant profiles"):
        # Check if profile already exists
        profile_key = json.dumps(profile, sort_keys=True)
        if profile_key in processed_profiles:
            print(
                f"\nSkipping already processed profile: {profile.get('name', 'Unknown')}"
            )
            continue

        print(f"\nProcessing profile: {profile}, {type(profile)}, {profile.keys()}")
        user_prompt = format_user_prompt(profile)
        response = agent.run(user_prompt)
        print("Response:")
        print(response)

        output_data = {"profile": profile, "response": response}
        all_results.append(output_data)
        processed_profiles.add(profile_key)

        # Save results after each profile is processed
        with open(output_file, "w", encoding="utf-8") as out_f:
            json.dump(all_results, out_f, ensure_ascii=False, indent=4)

        k += 1
        if k == 7:  # Process only the first seven NEW profiles for testing
            break
