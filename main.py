from agent.resident_agent import agent
import json
import os
from tqdm import tqdm
import sys

USER_PROMPT = """You are a French immigration law consultant. I am an HR in a firm based in {cityOfJob}, {postalCodeOfJob}, France.
            Help me determine the best residence permit options for a foreign national applicant based on their profile and the latest legal information available in the datasets.
            Focus on finding relevant legal texts, case law, and official guidelines and processes related to residence permits in France, using the tools at your disposition for exploring the legifrance and Service-Public databases. Always provide detailed reasoning for your conclusions and cite specific articles or cases you find.
            As soon as you have enough information, provide a comprehensive analysis of the applicant's eligibility for residence permits, the legal requirements, and the administrative procedures they should follow.
            If the information is not found in the datasets, say 'L'information n'est pas disponible dans les ensembles de données.'
            Give me the process in clear steps that I should follow as a HR, which documents I need, as well as for the applicant.
            Don't mix up the steps and documents for the HR and the applicant, as they have different roles in the process. Always provide specific legal citations to support your recommendations.
            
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
            - **Métier en tension:** {highlyDemandedSector}
            - **Proposed Annual Salary (gross):** {proposedSalary}
            - **Current Permit:** {currentTitreSejour}
            - **Current Permit Expiration Date:** {currentTitreSejourExpirationDate}
            
            ## YOUR TASKS
            1. **Find Legal Requirements**
            - Check if the applicant is a UE/EEE/Swiss citizen or not, and the implications for residence permits
            - If applicable, check bilateral agreements France-{nationality} (only once in the reasoning process)
            - Search information for articles relevant to residence permits for the applicant's profile
            - Be careful with the "métier en tension" status, as it can change the requirements and procedures significantly.
            - Find salary thresholds for work permits

            2. **Assess Eligibility**
            - Does salary {proposedSalary} EUR meet minimum requirements?
            - Which permit types qualify? (salarié, carte Talent, etc.)

            3. **Administrative Steps**
            - Search for Prefecture-specific procedures based on applicant's residence
            - Required documents, fees, timeline

            4. **Write the procedure and recommendations**
            - Based on all the above, write a clear recommendation for the applicant's best course of action, including any risks or alternative options.
            Write first the recommendation, then the detailed procedure with all the steps to follow, and the documents needed for each step. Always provide detailed reasoning and cite specific legal texts or official guidelines you find in the datasets to support your recommendations.
            Provide only the final recommendation and procedure in the final answer, first for the HR, then for the applicant, and not the reasoning steps. The reasoning steps should be sent as intermediate "step" events, while the final recommendation and procedure should be sent as a "result" event.
            Cite the specific articles, legal texts, or official guidelines you find in the datasets to support your recommendations.
            Your answer should be parsed in a json format following the output format I'll give you, and written in French. Steps numbers should be consistent between the step_by_step_procedure, the documents_by_step and the legal_citations_by_step, to clearly see which documents and legal citations correspond to which step of the procedure.
            """
OUTPUT_FORMAT = """
    ```json
    {{
        "general_recommendation": "<type of permit recommended and why>",
        "hr_recommendation": {{
            "step_by_step_procedure": ["<step1>", "<step2>"],
            "documents_by_step": {{
                "step1": ["<doc1>", "<doc2>"],
                "step2": ["<doc1>", "<doc2>"],
            }},
            "legal_citations_by_step": {{
                "step1": ["<citation1>", "<citation2>"],
                "step2": ["<citation1>", "<citation2>"],
            }},
        }},
        "applicant_recommendation": {{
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
    }}
    ```
    """
USER_PROMPT += OUTPUT_FORMAT


def format_user_prompt(data):
    return USER_PROMPT.format(**data)


if __name__ == "__main__":
    file = sys.argv[1]
    output_file = (
        sys.argv[2] if len(sys.argv) > 2 else "results/output_all_profiles.json"
    )

    with open(file) as f:
        applicant_profiles = json.load(f)

    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    all_results = []
    for profile in tqdm(applicant_profiles, desc="Processing applicant profiles"):
        print(f"\nProcessing profile: {profile}, {type(profile)}, {profile.keys()}")
        user_prompt = format_user_prompt(profile)
        response = agent.run(user_prompt)
        print("Response:")
        print(response)
        output_data = {"profile": profile, "response": response}
        all_results.append(output_data)

    with open(output_file, "w", encoding="utf-8") as out_f:
        json.dump(all_results, out_f, indent=2, ensure_ascii=False)
