from .base_rag_tool import BaseRAGTool


class CodeDuTravailRAGTool(BaseRAGTool):
    name = "search_code_du_travail"
    description = """Search French labor law texts from the Code du Travail (Legifrance).
    Use this to find specific articles, provisions, and regulations about employment law in France.
    Use only once in the reasoning process, to avoid redundancy. Use it after checking CESEDA to find information about work permits and authorization for foreign workers (autorisation de travail).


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
        super().__init__(collection_name="code_du_travail")

    def forward(self, query: str, top_k: int = 3) -> str:
        """Search Code du Travail legal texts"""
        retriever = self._index.as_retriever(similarity_top_k=top_k)
        results = retriever.retrieve(query)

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
