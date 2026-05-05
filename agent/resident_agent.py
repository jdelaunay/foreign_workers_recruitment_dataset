from smolagents import (
    CodeAgent,
    LiteLLMModel,
    PythonInterpreterTool,
    FinalAnswerTool,
)
from .tools.legi_rag_tool import CesedaRAGTool, BilateralRAGTool
from .tools.service_public_rag_tool import ServicePublicRAGTool
from .tools.prefectures_tools import PrefectureInfoTool
from .tools.domain_restricted_search_tool import (
    DomainRestrictedSearchTool,
    HierarchicalSemanticVisitWebpageTool,
)
from .tools.code_du_travail_rag_tool import CodeDuTravailRAGTool

model = LiteLLMModel(
    model_id="ollama_chat/qwen3.5:27b",  # Or try other Ollama-supported models
    num_ctx=8192,
    temperature=0,
)

prefecture_tool = PrefectureInfoTool()
allowed_domains = (
    prefecture_tool.prefecture_df["urls"]
    .apply(lambda x: x[0] if isinstance(x, list) and len(x) > 0 else None)
    .unique()
    .tolist()
)
domain_search_tool = DomainRestrictedSearchTool(allowed_domains=allowed_domains)

agent = CodeAgent(
    model=model,
    add_base_tools=False,  # Don't add any additional base tools like Duckduckgo
    planning_interval=2,
    max_steps=10,
    tools=[
        CesedaRAGTool(),  # Custom RAG tool for CESEDA
        BilateralRAGTool(),  # Custom RAG tool for bilateral agreements
        ServicePublicRAGTool(),  # Custom RAG tool for Service Public
        prefecture_tool,  # Custom tool to get prefecture info by postal code
        CodeDuTravailRAGTool(),  # Custom RAG tool for Code du Travail
        domain_search_tool,  # Custom tool for domain-restricted search
        HierarchicalSemanticVisitWebpageTool(),  # Custom tool for hierarchical semantic webpage visit
        PythonInterpreterTool(),
        FinalAnswerTool(),
    ],
)
