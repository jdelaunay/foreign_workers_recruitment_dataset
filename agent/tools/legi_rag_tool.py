from .base_rag_tool import BaseRAGTool


class CesedaRAGTool(BaseRAGTool):
    name = "search_ceseda_texts"
    description = """Search French legal texts from CESEDA.
    Use this to find specific legal articles, provisions, and regulations.
    
    Args:
        query: Legal question or search query (in French)
        top_k: Number of results to return (default: 3)
    """

    inputs = {
        "query": {"type": "string", "description": "Legal search query in French"},
        "top_k": {
            "type": "integer",
            "description": "Number of results (default: 3)",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self):
        super().__init__(collection_name="ceseda")

    def forward(self, query: str, top_k: int = 3) -> str:
        """Search legal texts"""
        retriever = self._index.as_retriever(similarity_top_k=top_k)
        results = retriever.retrieve(query)

        # Format results
        output = []
        for i, node in enumerate(results, 1):
            output.append(
                f"""Result {i}:
                Article: {node.metadata.get('article', 'N/A')}
                Code: {node.metadata.get('code', 'N/A')}
                Content: {node.text[:1000]}...
                Score: {node.score:.3f}
            """
            )

        return "\n".join(output)


class BilateralRAGTool(BaseRAGTool):
    name = "search_bilateral_agreements"
    description = """Search French legal texts from bilateral agreements.
    Use this to find specific bilateral agreements, which are agreements between France and other countries.
    These agreements are prioritized for foreign nationals from the listed countries, as they may have more favorable conditions for residence permits.
    Use only once in the reasoning process, to avoid redundancy. Use it at the beginning of the reasoning process to check if there are any relevant bilateral agreements for the applicant's nationality.

    Args:
        query: Legal question or search query (in French)
        top_k: Number of results to return (default: 3)
    """

    inputs = {
        "query": {"type": "string", "description": "Legal search query in French"},
        "top_k": {
            "type": "integer",
            "description": "Number of results (default: 3)",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self):
        super().__init__(collection_name="bilateral")

    def forward(self, query: str, top_k: int = 3) -> str:
        """Search legal texts"""
        retriever = self._index.as_retriever(similarity_top_k=top_k)
        results = retriever.retrieve(query)

        # Format results
        output = []
        for i, node in enumerate(results, 1):
            output.append(
                f"""Result {i}:
                Article: {node.metadata.get('article', 'N/A')}
                Code: {node.metadata.get('code', 'N/A')}
                Content: {node.text[:1000]}...
                Score: {node.score:.3f}
            """
            )

        return "\n".join(output)
