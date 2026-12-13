
import json
import math
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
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

MAX_LENGTH = 512
BATCH_SIZE = 1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# DATASET
# ============================================================

class ArticleDataset(Dataset):

    def __init__(self, file_path, tokenizer):
        self.examples = []

        print(f"Loading test dataset: {file_path}")

        with open(file_path, "r", encoding="utf-8") as file:
            for line in file:
                article = json.loads(line)

                title = article.get("title", "").strip()
                abstract = article.get("abstract", "").strip()

                if not title or not abstract:
                    continue

                text = f"Title: {title}\nAbstract: {abstract}"

                encoded = tokenizer(
                    text,
                    truncation=True,
                    max_length=MAX_LENGTH - 1,
                    add_special_tokens=True,
                )

                input_ids = encoded["input_ids"]
                input_ids.append(tokenizer.eos_token_id)

                self.examples.append(input_ids)

        print(f"Test articles loaded: {len(self.examples)}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return torch.tensor(self.examples[index], dtype=torch.long)


# ============================================================
# COLLATOR
# ============================================================

def collate_batch(batch, pad_token_id):

    max_len = max(len(item) for item in batch)

    input_ids = torch.full(
        (len(batch), max_len),
        pad_token_id,
        dtype=torch.long,
    )

    attention_mask = torch.zeros(
        (len(batch), max_len),
        dtype=torch.long,
    )

    for i, item in enumerate(batch):
        length = len(item)
        input_ids[i, :length] = item
        attention_mask[i, :length] = 1

    labels = input_ids.clone()
    labels[attention_mask == 0] = -100

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(model, loader, model_name):

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    print(f"\nEvaluating: {model_name}")

    with torch.inference_mode():

        for step, batch in enumerate(loader):

            batch = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(DEVICE == "cuda"),
            ):
                outputs = model(**batch)

            valid_tokens = (
                batch["labels"] != -100
            ).sum().item()

            total_loss += outputs.loss.item() * valid_tokens
            total_tokens += valid_tokens

            if (step + 1) % 100 == 0:
                current_loss = total_loss / total_tokens

                print(
                    f"{model_name} | "
                    f"Articles: {step + 1}/{len(loader)} | "
                    f"Loss: {current_loss:.4f}"
                )

    average_loss = total_loss / total_tokens
    perplexity = math.exp(average_loss)

    return {
        "model": model_name,
        "test_loss": average_loss,
        "perplexity": perplexity,
        "test_articles": len(loader.dataset),
        "test_tokens": total_tokens,
    }


# ============================================================
# MODEL LOADING
# ============================================================

def load_base_model():

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        use_kernels=False,
    )

    model.to(DEVICE)
    model.config.use_cache = False

    return model


# ============================================================
# MAIN
# ============================================================

def main():

    if DEVICE != "cuda":
        raise RuntimeError(
            "CUDA GPU not detected. Check your PyTorch installation."
        )

    if not TEST_FILE.exists():
        raise FileNotFoundError(f"Test dataset not found: {TEST_FILE}")

    if not ADAPTER_DIR.exists():
        raise FileNotFoundError(f"LoRA adapter not found: {ADAPTER_DIR}")

    print("=" * 60)
    print("AI RESEARCH ASSISTANT - MODEL EVALUATION")
    print("=" * 60)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Base model: {BASE_MODEL}")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        use_fast=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    dataset = ArticleDataset(TEST_FILE, tokenizer)

    if len(dataset) == 0:
        raise RuntimeError("No valid articles found in test dataset.")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda batch: collate_batch(
            batch, tokenizer.pad_token_id
        ),
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    # --------------------------------------------------------
    # 1. BASE MODEL
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("1. BASE MODEL")
    print("=" * 60)

    base_model = load_base_model()

    base_result = evaluate_model(
        base_model,
        loader,
        "Qwen2.5-0.5B-Instruct",
    )

    results.append(base_result)

    del base_model
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # 2. FINE-TUNED MODEL
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("2. FINE-TUNED MODEL")
    print("=" * 60)

    tuned_base = load_base_model()

    tuned_model = PeftModel.from_pretrained(
        tuned_base,
        ADAPTER_DIR,
    )

    tuned_result = evaluate_model(
        tuned_model,
        loader,
        "Qwen2.5-0.5B-Instruct + LoRA",
    )

    results.append(tuned_result)

    del tuned_model
    del tuned_base
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # COMPARISON
    # --------------------------------------------------------

    base_loss = base_result["test_loss"]
    tuned_loss = tuned_result["test_loss"]

    difference = tuned_loss - base_loss

    improvement = (
        (base_loss - tuned_loss) / base_loss
    ) * 100

    comparison = {
        "base_model": base_result,
        "fine_tuned_model": tuned_result,
        "loss_difference": difference,
        "loss_improvement_percent": improvement,
        "interpretation": (
            "Fine-tuned model has lower test loss."
            if difference < 0
            else "Base model has lower or equal test loss."
        ),
    }

    output_file = RESULTS_DIR / "model_comparison.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(comparison, file, indent=4)

    print("\n" + "=" * 60)
    print("FINAL COMPARISON")
    print("=" * 60)

    print(f"Base Test Loss:       {base_loss:.4f}")
    print(f"Fine-tuned Test Loss: {tuned_loss:.4f}")
    print(f"Loss Difference:      {difference:.4f}")
    print(f"Loss Improvement:     {improvement:.2f}%")

    print(f"\n{comparison['interpretation']}")
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
