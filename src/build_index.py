
import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "retrieval"
    / "s2orc_retrieval_50000.jsonl"
)

INDEX_DIR = BASE_DIR / "indexes" / "numpy"

EMBEDDINGS_FILE = (
    INDEX_DIR / "s2orc_50000_embeddings.npy"
)

METADATA_FILE = (
    INDEX_DIR / "s2orc_50000_metadata.jsonl"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BATCH_SIZE = 32
MAX_SEQUENCE_LENGTH = 256
EMBEDDING_DIMENSION = 384


# ============================================================
# DEVICE
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# MODEL
# ============================================================

def load_embedding_model():

    print("\nLoading embedding model...")
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {DEVICE}")

    model = SentenceTransformer(
        MODEL_NAME,
        device=DEVICE
    )

    model.max_seq_length = MAX_SEQUENCE_LENGTH

    dimension = model.get_sentence_embedding_dimension()

    if dimension != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Unexpected embedding dimension: {dimension}"
        )

    print("Embedding model loaded successfully.")

    return model


# ============================================================
# TEXT PREPARATION
# ============================================================

def prepare_article_text(article):

    title = (article.get("title") or "").strip()
    abstract = (article.get("abstract") or "").strip()

    return f"Title: {title}\nAbstract: {abstract}"


# ============================================================
# EMBEDDING GENERATION
# ============================================================

def generate_embeddings(model, texts):

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    return embeddings


# ============================================================
# BUILD INDEX
# ============================================================

def build_index():

    print("=" * 60)
    print("AI RESEARCH ASSISTANT")
    print("NUMPY EMBEDDING INDEX BUILDER")
    print("=" * 60)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    INDEX_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model = load_embedding_model()

    all_embeddings = []
    batch_texts = []
    batch_metadata = []

    processed = 0
    skipped = 0

    print("\nStarting article processing...")

    with (
        INPUT_FILE.open("r", encoding="utf-8") as input_file,
        METADATA_FILE.open("w", encoding="utf-8") as metadata_file
    ):

        for line_number, line in enumerate(input_file, start=1):

            line = line.strip()

            if not line:
                continue

            article = json.loads(line)

            title = (article.get("title") or "").strip()
            abstract = (article.get("abstract") or "").strip()

            if not title or not abstract:
                skipped += 1
                continue

            text = prepare_article_text(article)

            batch_texts.append(text)

            batch_metadata.append({
                "article_id": article.get("article_id"),
                "title": title,
                "abstract": abstract,
                "source": article.get("source", "S2ORC")
            })

            if len(batch_texts) >= BATCH_SIZE:

                embeddings = generate_embeddings(
                    model,
                    batch_texts
                )

                all_embeddings.append(embeddings)

                for metadata in batch_metadata:
                    metadata_file.write(
                        json.dumps(
                            metadata,
                            ensure_ascii=False
                        ) + "\n"
                    )

                processed += len(batch_texts)

                print(
                    f"Processed: {processed:,} articles"
                )

                batch_texts.clear()
                batch_metadata.clear()

        # Process final incomplete batch
        if batch_texts:

            embeddings = generate_embeddings(
                model,
                batch_texts
            )

            all_embeddings.append(embeddings)

            for metadata in batch_metadata:
                metadata_file.write(
                    json.dumps(
                        metadata,
                        ensure_ascii=False
                    ) + "\n"
                )

            processed += len(batch_texts)

            print(
                f"Processed: {processed:,} articles"
            )

    # ========================================================
    # SAVE EMBEDDINGS
    # ========================================================

    if not all_embeddings:
        raise RuntimeError(
            "No valid articles were processed."
        )

    print("\nCombining embedding batches...")

    embedding_matrix = np.concatenate(
        all_embeddings,
        axis=0
    )

    if embedding_matrix.shape[1] != EMBEDDING_DIMENSION:
        raise RuntimeError(
            "Unexpected embedding matrix dimension."
        )

    print("Saving embedding matrix...")

    np.save(
        EMBEDDINGS_FILE,
        embedding_matrix
    )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 60)
    print("EMBEDDING INDEX BUILD COMPLETED")
    print("=" * 60)

    print(f"Articles indexed: {processed:,}")
    print(f"Articles skipped: {skipped:,}")
    print(f"Embedding matrix: {embedding_matrix.shape}")
    print(f"Embedding dimension: {EMBEDDING_DIMENSION}")
    print(f"Data type: {embedding_matrix.dtype}")
    print(f"Device: {DEVICE}")

    print(f"\nEmbeddings: {EMBEDDINGS_FILE}")
    print(f"Metadata: {METADATA_FILE}")

    print(
        f"Embedding file size: "
        f"{EMBEDDINGS_FILE.stat().st_size / (1024 * 1024):.2f} MB"
    )

    print("=" * 60)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    build_index()
