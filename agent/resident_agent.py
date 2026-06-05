from smolagents import (
    CodeAgent,
    LiteLLMModel,
    PythonInterpreterTool,
    FinalAnswerTool,
)
from .tools.legi_rag_tool import CesedaRAGTool, BilateralRAGTool
from .tools.service_public_rag_tool import ServicePublicRAGTool
from .tools.code_du_travail_rag_tool import CodeDuTravailRAGTool


def get_model(
    model_id: str = "ollama_chat/qwen3.5:27b",
    num_ctx: int = 8192,
    temperature: float = 0.0,
):
    print(
        f"Loading model {model_id} with num_ctx={num_ctx} and temperature={temperature}..."
    )
    model = LiteLLMModel(
        model_id=model_id,  # Or try other Ollama-supported models
        num_ctx=num_ctx,
        temperature=temperature,
    )
    return model


def get_agent(
    model_id: str = "ollama_chat/qwen3.5:27b",
    num_ctx: int = 8192,
    temperature: float = 0.0,
):
    model = get_model(model_id=model_id, num_ctx=num_ctx, temperature=temperature)
    agent = CodeAgent(
        model=model,
        add_base_tools=False,  # Don't add any additional base tools like Duckduckgo
        planning_interval=2,
        max_steps=10,
        tools=[
            CesedaRAGTool(),  # Custom RAG tool for CESEDA
            BilateralRAGTool(),  # Custom RAG tool for bilateral agreements
            ServicePublicRAGTool(),  # Custom RAG tool for Service Public
            CodeDuTravailRAGTool(),  # Custom RAG tool for Code du Travail
            PythonInterpreterTool(),
            FinalAnswerTool(),
        ],
    )
    return agent
