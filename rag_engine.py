"""
RadiologyAI - RAG Engine
Medical knowledge retrieval using ChromaDB and sentence-transformers.
"""

import os
import chromadb
from chromadb.utils import embedding_functions

KNOWLEDGE_DIR = os.path.join(os.path.dirname(__file__), "knowledge_base")
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")


class MedicalRAGEngine:
    """Retrieval-Augmented Generation engine for medical knowledge."""

    def __init__(self):
        self.client = None
        self.collection = None
        self._initialize()

    def _initialize(self):
        """Initialize ChromaDB with sentence-transformer embeddings."""
        print("Initializing Medical RAG Engine...")

        # Use sentence-transformers for embeddings
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )

        # Create persistent ChromaDB client
        self.client = chromadb.PersistentClient(path=CHROMA_DIR)

        # Get or create the medical knowledge collection
        self.collection = self.client.get_or_create_collection(
            name="radiology_knowledge",
            embedding_function=self.embedding_fn,
            metadata={"description": "Medical radiology knowledge base"}
        )

        # Populate if empty
        if self.collection.count() == 0:
            self._populate_knowledge_base()

        print(f"RAG Engine ready. {self.collection.count()} knowledge chunks loaded.")

    def _populate_knowledge_base(self):
        """Load and chunk medical knowledge documents into ChromaDB."""
        print("Populating medical knowledge base...")

        if not os.path.exists(KNOWLEDGE_DIR):
            print(f"Knowledge directory not found: {KNOWLEDGE_DIR}")
            return

        documents = []
        metadatas = []
        ids = []
        chunk_id = 0

        for filename in os.listdir(KNOWLEDGE_DIR):
            if not filename.endswith(".txt"):
                continue

            filepath = os.path.join(KNOWLEDGE_DIR, filename)
            category = filename.replace(".txt", "")

            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()

            # Split into chunks by double newline (paragraph-level)
            chunks = [c.strip() for c in content.split("\n\n") if c.strip() and len(c.strip()) > 50]

            for chunk in chunks:
                documents.append(chunk)
                metadatas.append({
                    "source": filename,
                    "category": category,
                })
                ids.append(f"chunk_{chunk_id}")
                chunk_id += 1

        if documents:
            # Add in batches of 100
            batch_size = 100
            for i in range(0, len(documents), batch_size):
                batch_docs = documents[i:i + batch_size]
                batch_meta = metadatas[i:i + batch_size]
                batch_ids = ids[i:i + batch_size]
                self.collection.add(
                    documents=batch_docs,
                    metadatas=batch_meta,
                    ids=batch_ids,
                )

            print(f"Added {len(documents)} knowledge chunks to ChromaDB.")
        else:
            print("No knowledge documents found to populate.")

    def query(self, pathologies: list[str], n_results: int = 5) -> list[dict]:
        """
        Query the knowledge base for information about detected pathologies.
        Returns a list of relevant knowledge chunks.
        """
        if not pathologies:
            return []

        # Build query string from pathology names
        query_text = "Chest X-ray findings: " + ", ".join(
            [p.replace("_", " ") for p in pathologies]
        )

        try:
            results = self.collection.query(
                query_texts=[query_text],
                n_results=min(n_results, self.collection.count()) if self.collection.count() > 0 else 1,
            )

            knowledge_items = []
            if results and results["documents"]:
                for i, doc in enumerate(results["documents"][0]):
                    metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                    distance = results["distances"][0][i] if results["distances"] else 0
                    knowledge_items.append({
                        "content": doc,
                        "source": metadata.get("source", "unknown"),
                        "category": metadata.get("category", "general"),
                        "relevance_score": round(1 - (distance / 2), 3)  # Normalize distance to similarity
                    })

            return knowledge_items

        except Exception as e:
            print(f"RAG query error: {e}")
            return []

    def get_pathology_context(self, pathology_name: str) -> str:
        """Get specific context for a single pathology."""
        try:
            results = self.collection.query(
                query_texts=[f"{pathology_name.replace('_', ' ')} radiology diagnosis clinical significance"],
                n_results=3,
            )

            if results and results["documents"] and results["documents"][0]:
                return "\n\n".join(results["documents"][0])
            return ""

        except Exception as e:
            print(f"Pathology context error: {e}")
            return ""
