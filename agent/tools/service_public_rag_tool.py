from .base_rag_tool import BaseRAGTool


class ServicePublicRAGTool(BaseRAGTool):
    name = "search_legal_processes"
    description = """Search French administrative procedures and information from Service-Public.gouv.fr.

    Find information about:
    - Administrative procedures (démarches)
    - Citizens' rights and obligations  
    - Public services and benefits
    - Tax, employment, housing, family procedures

    Args:
        query: Question in French (e.g., "Comment obtenir un passeport?")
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
        super().__init__(collection_name="service_public")

    def forward(self, query: str, top_k: int = 3) -> str:
        """Search legal processes and guidelines"""
        retriever = self._index.as_retriever(similarity_top_k=top_k)
        results = retriever.retrieve(query)

        # Format results
        output = []
        for i, node in enumerate(results, 1):
            output.append(
                f"""Result {i}:
                URL: {node.metadata.get('url', 'N/A')}
                Content: {node.text[:1000]}...
                Score: {node.score:.3f}
            """
            )

        return "\n".join(output)
