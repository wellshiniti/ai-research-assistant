
import json
import hashlib
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "retrieval"
    / "s2orc_retrieval_50000.jsonl"
)

REPO_ID = "sentence-transformers/s2orc"
DATASET_CONFIG = "title-abstract-pair"

TARGET_ARTICLES = 50_000
MIN_ABSTRACT_WORDS = 50
BATCH_SIZE = 1000


AI_ML_KEYWORDS = [
    "artificial intelligence",
    "machine learning",
    "deep learning",
    "neural network",
    "neural networks",
    "natural language processing",
    "large language model",
    "language model",
    "transformer",
    "computer vision",
    "reinforcement learning",
    "generative adversarial network",
    "federated learning",
    "supervised learning",
    "unsupervised learning",
    "support vector machine",
    "random forest",
    "gradient boosting",
    "q-learning",
    "image classification",
    "object detection",
]


# ============================================================
# ARTICLE FILTER
# ============================================================

def is_ai_ml_article(title, abstract):
    title_lower = title.lower()
    abstract_lower = abstract.lower()

    return (
        any(keyword in title_lower for keyword in AI_ML_KEYWORDS)
        and any(keyword in abstract_lower for keyword in AI_ML_KEYWORDS)
    )


# ============================================================
# DATASET COLLECTION
# ============================================================

def collect_dataset():

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    api = HfApi()

    print("=" * 60)
    print("S2ORC DATASET COLLECTION")
    print("=" * 60)
    print(f"Repository: {REPO_ID}")
    print(f"Target articles: {TARGET_ARTICLES}")
    print(f"Output: {OUTPUT_FILE}")

    # List repository files
    files = api.list_repo_files(
        repo_id=REPO_ID,
        repo_type="dataset"
    )

    parquet_files = sorted(
        file
        for file in files
        if file.startswith(f"{DATASET_CONFIG}/")
        and file.endswith(".parquet")
    )

    if not parquet_files:
        raise RuntimeError(
            f"No Parquet files found in {DATASET_CONFIG}."
        )

    collected = 0
    scanned = 0
    seen_ids = set()

    print(f"\nParquet files found: {len(parquet_files)}")

    # Create output file
    with OUTPUT_FILE.open("w", encoding="utf-8") as output:

        for file_index, remote_file in enumerate(
            parquet_files,
            start=1
        ):

            if collected >= TARGET_ARTICLES:
                break

            print(
                f"\nReading file {file_index}/{len(parquet_files)}: "
                f"{remote_file}"
            )

            # Download Parquet shard
            local_file = hf_hub_download(
                repo_id=REPO_ID,
                repo_type="dataset",
                filename=remote_file
            )

            parquet = pq.ParquetFile(local_file)

            # Process records in batches
            for batch in parquet.iter_batches(
                batch_size=BATCH_SIZE,
                columns=["title", "abstract"]
            ):

                if collected >= TARGET_ARTICLES:
                    break

                for article in batch.to_pylist():

                    scanned += 1

                    title = (
                        article.get("title") or ""
                    ).strip()

                    abstract = (
                        article.get("abstract") or ""
                    ).strip()

                    # Basic validation
                    if not title or not abstract:
                        continue

                    if len(abstract.split()) < MIN_ABSTRACT_WORDS:
                        continue

                    # AI/ML filtering
                    if not is_ai_ml_article(title, abstract):
                        continue

                    # Generate unique article ID
                    article_id = hashlib.sha256(
                        f"{title}\n{abstract}".encode("utf-8")
                    ).hexdigest()

                    if article_id in seen_ids:
                        continue

                    seen_ids.add(article_id)

                    # Prepare record
                    record = {
                        "article_id": article_id,
                        "title": title,
                        "abstract": abstract,
                        "source": "S2ORC"
                    }

                    output.write(
                        json.dumps(
                            record,
                            ensure_ascii=False
                        ) + "\n"
                    )

                    collected += 1

                    # Progress
                    if collected % 500 == 0:
                        output.flush()

                        print(
                            f"Collected: {collected:,}/{TARGET_ARTICLES:,} "
                            f"| Scanned: {scanned:,}"
                        )

                    if collected >= TARGET_ARTICLES:
                        break

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 60)
    print("COLLECTION FINISHED")
    print("=" * 60)

    print(f"Articles collected: {collected:,}")
    print(f"Records scanned: {scanned:,}")
    print(f"Target: {TARGET_ARTICLES:,}")
    print(f"Output: {OUTPUT_FILE}")

    if collected < TARGET_ARTICLES:
        print(
            "\nWARNING: The target was not reached. "
            f"Only {collected:,} eligible articles were found."
        )

    else:
        print("\nSUCCESS: Target reached.")

    print("=" * 60)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    collect_dataset()
