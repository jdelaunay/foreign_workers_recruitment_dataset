from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from smolagents import Tool
import chromadb


class BaseRAGTool(Tool):
    name = "base_rag_tool"
    description = """RAG tool template for searching legal texts. Extend this class and implement the forward method.
    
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

    def __init__(self, collection_name="ceseda"):
        super().__init__()
        self._index = None
        self._collection_name = collection_name
        self._setup_rag()

    def _setup_rag(self):
        """Load pre-built index"""
        print("Loading pre-built RAG index...")

        embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3")

        # Load from disk
        chroma_client = chromadb.PersistentClient(path="./chroma_db")
        chroma_collection = chroma_client.get_collection(self._collection_name)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

        self._index = VectorStoreIndex.from_vector_store(
            vector_store,
            embed_model=embed_model,
        )

        print("✓ RAG index loaded")

    def forward(self, query: str, top_k: int = 3) -> str:
        """Search legal texts"""
        pass
