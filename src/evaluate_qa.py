
import json
import random
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# ============================================================
# CONFIGURATION
# ============================================================

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TEST_FILE = PROJECT_ROOT / "data" / "processed" / "test.jsonl"
ADAPTER_DIR = PROJECT_ROOT / "models" / "ai-research-assistant-lora"
RESULTS_DIR = PROJECT_ROOT / "results"

BASE_OUTPUT = RESULTS_DIR / "qa_base.jsonl"
TUNED_OUTPUT = RESULTS_DIR / "qa_finetuned.jsonl"
COMPARISON_OUTPUT = RESULTS_DIR / "qa_comparison.jsonl"

NUM_ARTICLES = 20
MAX_INPUT_TOKENS = 768
MAX_NEW_TOKENS = 120
SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# QUESTIONS
# ============================================================

QUESTIONS = [
    {
        "type": "research_problem",
        "question": (
            "What research problem does this paper address?"
        ),
    },
    {
        "type": "research_objective",
        "question": (
            "What is the main objective of this research?"
        ),
    },
    {
        "type": "methodology",
        "question": (
            "What methodology or methods were used in this research?"
        ),
    },
    {
        "type": "contributions",
        "question": (
            "What are the main contributions of this research?"
        ),
    },
    {
        "type": "results_and_conclusions",
        "question": (
            "What are the main findings and conclusions of this research?"
        ),
    },
]


# ============================================================
# DATA LOADING
# ============================================================

def load_articles():

    articles = []

    with open(TEST_FILE, "r", encoding="utf-8") as file:
        for line in file:
            article = json.loads(line)

            if article.get("title") and article.get("abstract"):
                articles.append(article)

    if not articles:
        raise RuntimeError("No valid test articles found.")

    rng = random.Random(SEED)

    selected = rng.sample(
        articles,
        min(NUM_ARTICLES, len(articles)),
    )

    print(f"Selected articles: {len(selected)}")

    return selected


# ============================================================
# MODEL LOADING
# ============================================================

def load_model(use_adapter=False):

    print("\nLoading base model...")

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        use_kernels=False,
    )

    model.to(DEVICE)

    if use_adapter:
        print("Loading LoRA adapter...")
        model = PeftModel.from_pretrained(
            model,
            ADAPTER_DIR,
        )

    model.eval()
    model.config.use_cache = True

    return model


# ============================================================
# GENERATION
# ============================================================

def generate_answer(model, tokenizer, article, question):

    title = article["title"].strip()
    abstract = article["abstract"].strip()

    user_message = f"""
You are an AI research assistant specialized in Artificial Intelligence
and Machine Learning.

Answer the question using ONLY the scientific article information below.

If the abstract does not contain enough information to answer, explicitly
say that the information is not specified in the abstract.
Do not invent methods, results, or contributions.

ARTICLE TITLE:
{title}

ARTICLE ABSTRACT:
{abstract}

QUESTION:
{question}

Provide a concise and technically accurate answer.
"""

    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise scientific research assistant. "
                "Use only the provided article context."
            ),
        },
        {
            "role": "user",
            "content": user_message,
        },
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_TOKENS,
        add_special_tokens=False,
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(DEVICE == "cuda"),
        ):
            output = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

    generated_tokens = output[0][inputs["input_ids"].shape[1]:]

    answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    ).strip()

    return answer


# ============================================================
# EVALUATE ONE MODEL
# ============================================================

def evaluate_model(model, tokenizer, articles, model_name, output_file):

    total = len(articles) * len(QUESTIONS)
    completed = 0

    print(f"\nEvaluating: {model_name}")
    print(f"Total answers expected: {total}")

    with open(output_file, "w", encoding="utf-8") as file:

        for article_index, article in enumerate(articles, start=1):

            for question_data in QUESTIONS:

                answer = generate_answer(
                    model,
                    tokenizer,
                    article,
                    question_data["question"],
                )

                result = {
                    "article_id": article.get("id"),
                    "article_title": article["title"],
                    "question_type": question_data["type"],
                    "question": question_data["question"],
                    "answer": answer,
                    "model": model_name,
                }

                file.write(
                    json.dumps(result, ensure_ascii=False) + "\n"
                )

                file.flush()

                completed += 1

                print(
                    f"{model_name}: "
                    f"{completed}/{total} | "
                    f"Article {article_index}/{len(articles)} | "
                    f"{question_data['type']}"
                )

    print(f"Results saved: {output_file}")


# ============================================================
# COMPARISON FILE
# ============================================================

def create_comparison():

    with open(BASE_OUTPUT, "r", encoding="utf-8") as file:
        base_results = [
            json.loads(line) for line in file
        ]

    with open(TUNED_OUTPUT, "r", encoding="utf-8") as file:
        tuned_results = [
            json.loads(line) for line in file
        ]

    if len(base_results) != len(tuned_results):
        raise RuntimeError(
            "Different number of answers between models."
        )

    comparisons = []

    for base, tuned in zip(base_results, tuned_results):

        comparisons.append({
            "article_id": base["article_id"],
            "article_title": base["article_title"],
            "question_type": base["question_type"],
            "question": base["question"],
            "base_answer": base["answer"],
            "fine_tuned_answer": tuned["answer"],
        })

    with open(
        COMPARISON_OUTPUT,
        "w",
        encoding="utf-8",
    ) as file:

        for item in comparisons:
            file.write(
                json.dumps(item, ensure_ascii=False) + "\n"
            )

    print(f"\nComparison saved: {COMPARISON_OUTPUT}")


# ============================================================
# MAIN
# ============================================================

def main():

    if DEVICE != "cuda":
        raise RuntimeError("CUDA GPU not detected.")

    if not TEST_FILE.exists():
        raise FileNotFoundError(TEST_FILE)

    if not ADAPTER_DIR.exists():
        raise FileNotFoundError(ADAPTER_DIR)

    print("=" * 60)
    print("AI RESEARCH ASSISTANT - QA EVALUATION")
    print("=" * 60)
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        use_fast=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    articles = load_articles()

    # --------------------------------------------------------
    # BASE MODEL
    # --------------------------------------------------------

    base_model = load_model(use_adapter=False)

    evaluate_model(
        base_model,
        tokenizer,
        articles,
        "base",
        BASE_OUTPUT,
    )

    del base_model
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # FINE-TUNED MODEL
    # --------------------------------------------------------

    tuned_model = load_model(use_adapter=True)

    evaluate_model(
        tuned_model,
        tokenizer,
        articles,
        "fine_tuned",
        TUNED_OUTPUT,
    )

    del tuned_model
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # COMPARISON
    # --------------------------------------------------------

    create_comparison()

    print("\nQA evaluation completed successfully.")


if __name__ == "__main__":
    main()
