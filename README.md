# Foreign Workers Recruitment Dataset

A benchmark dataset and evaluation framework for assessing LLM agents on French immigration permit recommendation. The project generates synthetic applicant profiles, runs a RAG-powered agent to recommend residence permits, and measures agreement with human expert annotations.

## Overview

Given a foreign worker's applicant profile (nationality, education, employment status, current permit, etc.) and a job offer in France, the task is to recommend the appropriate French residence permit (*titre de séjour*) along with required documents and legal citations.

The pipeline has three main stages:

1. **Dataset generation** — synthetic applicant profiles sampled from realistic demographic distributions
2. **Agent inference** — a RAG-based LLM agent queries legal corpora and outputs a structured JSON recommendation
3. **Evaluation** — human annotators review outputs; inter-annotator agreement (Cohen's κ, F1) is computed against expert labels

## Repository Structure

```text
.
├── profile_generation/            # Synthetic applicant profile generation (package)
│   ├── constants.py               # Enumerations, distributions, reference data
│   ├── dates.py                   # Date sampling / parsing helpers
│   ├── geography.py               # Nationality, residence, cities, place of birth
│   ├── education.py               # Education level and French-degree sampling
│   ├── family.py                  # Marital status and children
│   ├── presence.py                # Presence-in-France fields (entry date, visa)
│   ├── titles.py                  # Titre-de-séjour selection, dates, objective
│   ├── coherence.py               # Enforce / check the coherence rules
│   ├── generator.py               # Assemble a full profile
│   └── cli.py                     # CLI driver (generate, plot, save)
├── generate_applicant_profiles.py  # Thin entry point -> profile_generation
├── build_rag_index.py              # Builds ChromaDB vector indices from legal datasets
├── main.py                         # Runs the agent on a batch of profiles
├── iaa.py                          # Inter-annotator agreement analysis (Cohen's κ, F1)
├── checking/
│   └── citations.py                # Verifies cited legal articles exist in ChromaDB
├── agent/
│   ├── resident_agent.py           # smolagents CodeAgent definition
│   ├── chroma_client.py            # ChromaDB client
│   └── tools/                      # RAG tools (CESEDA, bilateral, Service-Public, Code du Travail)
├── configs/                        # Model configurations (Qwen, DeepSeek, Gemma, Ministral)
├── curated_dataset/                # 52 expert-annotated gold-standard responses
├── chroma_db/                      # Persisted ChromaDB vector store
```

## Agent

The agent (`agent/`) is a [`smolagents`](https://github.com/huggingface/smolagents) `CodeAgent` backed by a locally-served LLM via [LiteLLM](https://github.com/BerriAI/litellm) (default: `qwen3.5:27b` via Ollama). It has four RAG tools:

| Tool | Legal source |
| --- | --- |
| `CesedaRAGTool` | CESEDA (Code de l'Entrée et du Séjour des Étrangers) |
| `BilateralRAGTool` | Franco-bilateral agreements (Algeria, Morocco, Tunisia, etc.) |
| `ServicePublicRAGTool` | service-public.gouv.fr administrative procedures |
| `CodeDuTravailRAGTool` | Code du Travail (salary thresholds, work conditions) |

Legal texts are sourced from [AgentPublic/MediaTech](https://huggingface.co/collections/AgentPublic/mediatech) on Hugging Face and indexed into ChromaDB using sentence-transformers embeddings.

The agent outputs a JSON object in French with four fields:

```json
{
  "general_recommendation": "<permit type>",
  "justification": "<reasoning>",
  "required_documents": ["<doc1>", ...],
  "legal_citations": ["<Article L.xxx-yy | CESEDA>", "<Fxxxxx | Service-Public>", ...]
}
```

## Dataset Generation

The `profile_generation/` package samples profiles according to INSEE foreign-born population statistics. Nationality distributions, education levels, salary, and permit types are all drawn from real French demographic data. Algerian nationals are handled separately under the 1968 Franco-Algerian agreement. Every profile is passed through the coherence rules (`coherence.py`) before being emitted.

```bash
python generate_applicant_profiles.py [N]      # or: python -m profile_generation [N]
# outputs applicant_profiles/applicant_profiles_<timestamp>.json
```

## Running the Agent

```bash
# Build the RAG index first (only needed once)
python build_rag_index.py

# Run the agent on a profile batch
python main.py applicant_profiles/<file>.json configs/qwen35.json
# outputs results/<model>_final_output_annotated_profiles.json
```

The runner resumes from an existing output file if interrupted, skipping already-processed profiles.


## Requirements

Python 3.10+. Install dependencies:

```bash
pip install -r requirements.txt
```

A running [Ollama](https://ollama.ai) instance is required for local inference. The default model is `qwen3.5:27b`; alternatives (DeepSeek-R1-32B, Gemma 4, Ministral-8B) are configured in `configs/`.

## License

See [LICENSE](LICENSE).
