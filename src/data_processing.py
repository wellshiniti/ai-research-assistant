
import hashlib
import json
import random
import re
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "s2orc_ai_ml_10000.jsonl"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_FILE = OUTPUT_DIR / "ai_ml_processed.jsonl"
TRAIN_FILE = OUTPUT_DIR / "train.jsonl"
VALIDATION_FILE = OUTPUT_DIR / "validation.jsonl"
TEST_FILE = OUTPUT_DIR / "test.jsonl"

RANDOM_SEED = 42

TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10

MIN_ABSTRACT_WORDS = 50


# ============================================================
# TEXT PROCESSING
# ============================================================

def clean_text(text):
    """Normalize whitespace and remove unnecessary line breaks."""

    if not isinstance(text, str):
        return ""

    text = text.replace("\n", " ")
    text = text.replace("\r", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def generate_article_id(title, abstract):
    """Generate a stable ID based on article content."""

    content = f"{title}|{abstract}"

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def classify_article(title, abstract):
    """Assign one or more AI/ML categories using keywords."""

    text = f"{title} {abstract}".lower()

    categories = {
        "Artificial Intelligence": [
            "artificial intelligence",
            "intelligent system",
            "ai-based",
        ],
        "Machine Learning": [
            "machine learning",
            "machine-learning",
            "classification",
            "prediction model",
        ],
        "Deep Learning": [
            "deep learning",
            "neural network",
            "deep neural",
            "transformer",
        ],
        "Natural Language Processing": [
            "natural language processing",
            "nlp",
            "language model",
            "text mining",
            "large language model",
        ],
        "Computer Vision": [
            "computer vision",
            "image recognition",
            "image classification",
            "object detection",
        ],
        "Reinforcement Learning": [
            "reinforcement learning",
            "policy learning",
            "reward function",
        ],
    }

    detected = []

    for category, keywords in categories.items():
        if any(keyword in text for keyword in keywords):
            detected.append(category)

    return detected


# ============================================================
# DATA LOADING AND PROCESSING
# ============================================================

def load_and_process_dataset():
    """Load the raw JSONL file and normalize all articles."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    articles = []
    seen_ids = set()

    total_records = 0
    rejected_records = 0

    with INPUT_FILE.open("r", encoding="utf-8") as file:

        for line in file:
            total_records += 1

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                rejected_records += 1
                continue

            title = clean_text(record.get("title", ""))
            abstract = clean_text(record.get("abstract", ""))

            if not title or not abstract:
                rejected_records += 1
                continue

            if len(abstract.split()) < MIN_ABSTRACT_WORDS:
                rejected_records += 1
                continue

            article_id = (
                record.get("id")
                or record.get("article_id")
                or generate_article_id(title, abstract)
            )

            article_id = str(article_id)

            if article_id in seen_ids:
                continue

            seen_ids.add(article_id)

            article = {
                "id": article_id,
                "title": title,
                "abstract": abstract,
                "categories": classify_article(title, abstract),
                "word_count": len(abstract.split()),
                "source": "S2ORC",
            }

            articles.append(article)

    print("\nDATA PROCESSING SUMMARY")
    print("-" * 40)
    print(f"Records read:       {total_records}")
    print(f"Articles processed: {len(articles)}")
    print(f"Records rejected:   {rejected_records}")

    return articles


# ============================================================
# FILE EXPORT
# ============================================================

def save_jsonl(data, output_file):
    """Save records in JSON Lines format."""

    with output_file.open("w", encoding="utf-8") as file:

        for record in data:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    print(f"Saved: {output_file}")


# ============================================================
# DATASET SPLITTING
# ============================================================

def split_dataset(articles):
    """Split articles into train, validation and test sets."""

    shuffled_articles = articles.copy()

    random.Random(RANDOM_SEED).shuffle(shuffled_articles)

    total = len(shuffled_articles)

    train_size = int(total * TRAIN_RATIO)
    validation_size = int(total * VALIDATION_RATIO)

    train_set = shuffled_articles[:train_size]

    validation_set = shuffled_articles[
        train_size:train_size + validation_size
    ]

    test_set = shuffled_articles[
        train_size + validation_size:
    ]

    return train_set, validation_set, test_set


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 50)
    print("AI RESEARCH ASSISTANT - DATA PROCESSING")
    print("=" * 50)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    articles = load_and_process_dataset()

    if not articles:
        raise ValueError("No valid articles were found.")

    # Save the complete processed dataset
    save_jsonl(articles, PROCESSED_FILE)

    # Split at article level to prevent data leakage
    train_set, validation_set, test_set = split_dataset(
        articles
    )

    # Save the three datasets
    save_jsonl(train_set, TRAIN_FILE)
    save_jsonl(validation_set, VALIDATION_FILE)
    save_jsonl(test_set, TEST_FILE)

    print("\nDATASET SPLIT SUMMARY")
    print("-" * 40)
    print(f"Total articles: {len(articles)}")
    print(f"Training:       {len(train_set)}")
    print(f"Validation:     {len(validation_set)}")
    print(f"Test:           {len(test_set)}")

    print("\nProcessing completed successfully.")


if __name__ == "__main__":
    main()
