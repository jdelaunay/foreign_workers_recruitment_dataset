from datasets import load_dataset
import pandas as pd
from llama_index.core import VectorStoreIndex, Document, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb
import numpy as np
import json
import re


def save_documents_to_chromadb(
    chroma_client, documents, embeddings, collection_name="ceseda", batch_size=5000
):
    """
    Save documents with pre-computed embeddings to ChromaDB in batches.

    Args:
        chroma_client: ChromaDB client
        documents: List of LlamaIndex Document objects
        embeddings: List of embedding vectors corresponding to documents
        collection_name: Name of the ChromaDB collection
        batch_size: Number of documents to add per batch (default: 5000, max safe: 5461)
    """
    # Delete existing collection
    try:
        chroma_client.delete_collection(collection_name)
        print(f"Deleted existing collection: {collection_name}")
    except:
        pass

    # Create collection
    chroma_collection = chroma_client.get_or_create_collection(collection_name)

    # Prepare all data
    print(f"Adding {len(documents)} documents with pre-computed embeddings...")

    ids = [f"doc_{i}" for i in range(len(documents))]
    texts = [doc.text for doc in documents]
    metadatas = [doc.metadata for doc in documents]

    # Convert embeddings to list if needed
    embeddings_list = []
    for emb in embeddings:
        if isinstance(emb, np.ndarray):
            embeddings_list.append(emb.tolist())
        elif isinstance(emb, str):
            embeddings_list.append(json.loads(emb))
        else:
            embeddings_list.append(emb)

    # Add in batches
    total_docs = len(documents)
    num_batches = (total_docs + batch_size - 1) // batch_size  # Ceiling division

    for i in range(0, total_docs, batch_size):
        end_idx = min(i + batch_size, total_docs)
        batch_num = i // batch_size + 1

        print(f"  Adding batch {batch_num}/{num_batches} (docs {i} to {end_idx-1})...")

        chroma_collection.add(
            ids=ids[i:end_idx],
            embeddings=embeddings_list[i:end_idx],
            documents=texts[i:end_idx],
            metadatas=metadatas[i:end_idx],
        )

    print(f"✓ Added {len(documents)} documents to {collection_name}")

    # Verify the collection
    count = chroma_collection.count()
    print(f"✓ Collection '{collection_name}' now contains {count} documents")

    # Test query to verify
    if count > 0:
        test_result = chroma_collection.peek(limit=1)
        print(
            f"✓ Sample document ID: {test_result['ids'][0] if test_result['ids'] else 'None'}"
        )

    return chroma_collection


def extract_precomputed_embeddings(metadata, embedding_key="embeddings_bge-m3"):
    """Extract pre-computed embeddings from the metadata."""
    embedding = metadata.get(embedding_key, None)
    if embedding is None:
        raise ValueError(
            f"No embedding found for item with title: {metadata.get('title', 'Unknown')}"
        )

    # If embedding is a JSON string, parse it
    if isinstance(embedding, str):
        embedding = json.loads(embedding)

    # Ensure embedding is a list of floats
    if isinstance(embedding, np.ndarray):
        embedding = embedding.tolist()

    return embedding


def filter_ceseda(example):
    """Filter for CESEDA documents in valid status."""
    return (
        "code de l'entrée et du séjour des étrangers et du droit d'asile"
        in example["title"].lower()
    )


def filter_code_du_travail(example):
    """Filter for specific Code du Travail articles in valid status."""
    return example["full_title"].lower().startswith("code du travail") and re.match(
        r"^[A-Z]522[1-4]", example["number"]
    )


def filter_bilateral(example):
    """Filter for bilateral agreement documents with specific terms."""
    category = example["category"].upper()
    if category not in {"DECRET", "DECRET_LOI"}:
        return False

    # Only lowercase once
    title = example["full_title"].lower()

    # Short-circuit evaluation with all()
    return (
        "république française" in title
        and any(
            term in title for term in ("accord", "convention", "déclaration conjointe")
        )
        and any(term in title for term in ("personnes", "sejour", "emploi"))
    )


def filter_legifrance_datasets(dataset):
    """Filter dataset to return both CESEDA, Code du Travail and bilateral agreement documents."""
    VALID_STATUSES = {"VIGUEUR", "MODIFIE"}

    # Combined filter: keep only documents that match either criterion
    def combined_filter(example):
        if example["status"] not in VALID_STATUSES:
            return False
        else:
            return (
                filter_ceseda(example)
                or filter_bilateral(example)
                or filter_code_du_travail(example)
            )

    def tag_document(example):
        if filter_ceseda(example):
            return {"doc_type": "ceseda"}
        if filter_bilateral(example):
            return {"doc_type": "bilateral"}
        if filter_code_du_travail(example):
            return {"doc_type": "code_du_travail"}
        return {"doc_type": ""}

    # Single pass to get relevant subset
    relevant_data = dataset.filter(combined_filter)

    # Single classification pass, then cheap equality filters on the new column
    tagged = relevant_data.map(tag_document)
    ceseda_data = tagged.filter(lambda x: x["doc_type"] == "ceseda")
    bilateral_data = tagged.filter(lambda x: x["doc_type"] == "bilateral")
    code_du_travail_data = tagged.filter(lambda x: x["doc_type"] == "code_du_travail")

    return ceseda_data, bilateral_data, code_du_travail_data


def convert_legifrance_to_document(legifrance_data, with_numbering=False):
    """Convert Legifrance data to LlamaIndex documents and extract embeddings."""

    documents = []
    embeddings = []
    for item in legifrance_data:
        # Build text content
        text_parts = [
            f"Titre : {item.get('title', '')}",
            f"Article : {item.get('full_title', '')}",
            f"Statut : {item.get('status', '')}",
        ]

        if with_numbering:
            text_parts.extend(
                [
                    f"Code : {item.get('number', '')}",
                    "Section :",
                    f"{item.get('subtitles', '')}",
                ]
            )
        text_parts.append(f"Contenu : {item.get('text', '')}")

        text = "\n".join(text_parts)

        # Build metadata
        metadata = {
            "article": item.get("full_title", ""),
            "title": item.get("title", ""),
        }

        if with_numbering:
            metadata["code"] = item.get("number", "")
            metadata["section"] = item.get("subtitles", "")

        # Create document
        doc = Document(
            text=text.strip(),
            metadata=metadata,
        )

        documents.append(doc)
        embeddings.append(extract_precomputed_embeddings(item))

    print(f"Prepared {len(documents)} legal documents with embeddings")
    return documents, embeddings


def convert_service_public_to_document(service_public_data):
    """Convert Service Public data to LlamaIndex documents and extract embeddings."""
    documents = []
    embeddings = []

    for item in service_public_data:
        text = f"""Titre : {item.get('title', '')}\n
Contexte : {"".join(item.get("context", ""))}\n
Texte : {item.get('text', '')}\n
Services Web : {item.get('webservice', '')}
"""
        doc = Document(
            text=text.strip(),
            metadata={
                "chunk_id": item.get("chunk_id", ""),
                "url": item.get("url", ""),
                "title": item.get("title", ""),
                "context": "".join(item.get("context", "")),
            },
        )
        documents.append(doc)
        embeddings.append(extract_precomputed_embeddings(item))

    print(f"Prepared {len(documents)} Service Public documents with embeddings")
    print(f"Sample document:\n{documents[0].text[:500]}...")
    if embeddings:
        print(f"Embedding dimension: {len(embeddings[0])}")
    return documents, embeddings


def build_legifrance_documents():
    """Load and prepare CESEDA documents with embeddings."""
    print("Loading legal dataset...")
    dataset = load_dataset("AgentPublic/legi", split="train")

    print("🔍 Filtering Legifrance articles...")
    ceseda_data, bilateral_data, code_du_travail_data = filter_legifrance_datasets(
        dataset
    )

    print(f"✓ Found {len(ceseda_data)} CESEDA articles")
    print(f"✓ Found {len(bilateral_data)} bilateral agreement articles")
    print(f"✓ Found {len(code_du_travail_data)} Code du Travail articles")

    return (
        convert_legifrance_to_document(ceseda_data, with_numbering=True),
        convert_legifrance_to_document(bilateral_data, with_numbering=False),
        convert_legifrance_to_document(code_du_travail_data, with_numbering=True),
    )


def build_service_public_documents():
    """Load and prepare Service Public documents with embeddings."""
    print("Loading Service Public dataset...")
    dataset = load_dataset("AgentPublic/service-public", split="train")

    return convert_service_public_to_document(dataset)


# Main execution
if __name__ == "__main__":
    # Initialize ChromaDB
    print("💾 Initializing ChromaDB...")
    chroma_client = chromadb.PersistentClient(path="./chroma_db")

    # Build and save Service Public documents
    print("\n" + "=" * 80)
    print("PROCESSING SERVICE PUBLIC DATASET")
    print("=" * 80)
    service_public_documents, service_public_embeddings = (
        build_service_public_documents()
    )
    service_public_collection = save_documents_to_chromadb(
        chroma_client,
        service_public_documents,
        service_public_embeddings,
        collection_name="service_public",
    )

    # Build and save Legifrance documents
    print("\n" + "=" * 80)
    print("PROCESSING LEGIFRANCE DATASET")
    print("=" * 80)
    (
        (ceseda_documents, ceseda_embeddings),
        (
            bilateral_documents,
            bilateral_embeddings,
        ),
        (code_du_travail_documents, code_du_travail_embeddings),
    ) = build_legifrance_documents()
    ceseda_collection = save_documents_to_chromadb(
        chroma_client, ceseda_documents, ceseda_embeddings, collection_name="ceseda"
    )
    bilateral_collection = save_documents_to_chromadb(
        chroma_client,
        bilateral_documents,
        bilateral_embeddings,
        collection_name="bilateral",
    )
    code_du_travail_collection = save_documents_to_chromadb(
        chroma_client,
        code_du_travail_documents,
        code_du_travail_embeddings,
        collection_name="code_du_travail",
    )

    # Final verification
    print("\n" + "=" * 80)
    print("FINAL VERIFICATION")
    print("=" * 80)
    all_collections = chroma_client.list_collections()
    for collection in all_collections:
        print(f"Collection: {collection.name}")
        print(f"  - Document count: {collection.count()}")
        if collection.count() > 0:
            peek = collection.peek(limit=1)
            print(f"  - Sample ID: {peek['ids'][0]}")
            print(f"  - Sample metadata: {peek['metadatas'][0]}")

    print("\n✓ RAG system ready with pre-computed embeddings!")
