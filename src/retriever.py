
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent.parent

INDEX_DIR = BASE_DIR / "indexes" / "numpy"

EMBEDDINGS_FILE = INDEX_DIR / "s2orc_50000_embeddings.npy"
METADATA_FILE = INDEX_DIR / "s2orc_50000_metadata.jsonl"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class SemanticRetriever:
    def __init__(self):
        print("Loading semantic index...")

        if not EMBEDDINGS_FILE.exists():
            raise FileNotFoundError(
                f"Embeddings file not found: {EMBEDDINGS_FILE}"
            )

        if not METADATA_FILE.exists():
            raise FileNotFoundError(
                f"Metadata file not found: {METADATA_FILE}"
            )

        self.embeddings = np.load(
            EMBEDDINGS_FILE,
            mmap_mode="r"
        )

        self.metadata = []

        with open(METADATA_FILE, "r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    self.metadata.append(json.loads(line))

        if len(self.embeddings) != len(self.metadata):
            raise ValueError(
                "Embeddings and metadata have different sizes: "
                f"{len(self.embeddings)} vs {len(self.metadata)}"
            )

        print(f"Loaded {len(self.metadata):,} articles.")
        print("Loading embedding model...")

        self.model = SentenceTransformer(
            EMBEDDING_MODEL,
            device="cuda",
        )

        print("Retriever ready.")

    def search(self, query: str, top_k: int = 5):
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        top_k = min(top_k, len(self.metadata))

        query_embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        similarities = self.embeddings @ query_embedding

        candidate_indices = np.argpartition(
            similarities,
            -top_k
        )[-top_k:]

        ranked_indices = candidate_indices[
            np.argsort(similarities[candidate_indices])[::-1]
        ]

        results = []

        for index in ranked_indices:
            article = self.metadata[int(index)]

            results.append({
                "article_id": article.get("article_id"),
                "title": article.get("title", ""),
                "abstract": article.get("abstract", ""),
                "source": article.get("source", ""),
                "score": float(similarities[index]),
            })

        return results


if __name__ == "__main__":
    retriever = SemanticRetriever()

    print("\nSemantic Search Test")
    print("--------------------")

    while True:
        query = input("\nEnter your research question (or 'exit'): ")

        if query.lower().strip() == "exit":
            break

        try:
            results = retriever.search(query, top_k=5)

            for position, article in enumerate(results, start=1):
                print(f"\n[{position}] {article['title']}")
                print(f"Similarity: {article['score']:.4f}")
                print(f"Article ID: {article['article_id']}")
                print(f"\nAbstract:\n{article['abstract'][:700]}...")
                print("-" * 70)

        except Exception as error:
            print(f"Search error: {error}")
