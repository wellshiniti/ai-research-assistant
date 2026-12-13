
import json
import math
import os
from pathlib import Path

os.environ["USE_KERNELS"] = "0"

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, TaskType, get_peft_model


# ============================================================
# CONFIGURATION
# ============================================================

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_FILE = PROJECT_ROOT / "data" / "processed" / "train.jsonl"
VALIDATION_FILE = PROJECT_ROOT / "data" / "processed" / "validation.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "models" / "ai-research-assistant-lora"

MAX_LENGTH = 512
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8
EPOCHS = 2
LEARNING_RATE = 2e-4
MAX_VALIDATION_BATCHES = 200

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# DATASET
# ============================================================

class ArticleDataset(Dataset):

    def __init__(self, file_path, tokenizer):
        self.examples = []

        print(f"Loading: {file_path}")

        with open(file_path, "r", encoding="utf-8") as file:
            for line in file:
                article = json.loads(line)

                title = article.get("title", "").strip()
                abstract = article.get("abstract", "").strip()

                if not title or not abstract:
                    continue

                text = (
                    f"Title: {title}\n"
                    f"Abstract: {abstract}"
                )

                encoded = tokenizer(
                    text,
                    truncation=True,
                    max_length=MAX_LENGTH - 1,
                    add_special_tokens=True,
                )

                input_ids = encoded["input_ids"]
                input_ids.append(tokenizer.eos_token_id)

                self.examples.append(input_ids)

        print(f"Loaded {len(self.examples)} articles.")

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

def evaluate(model, loader):

    model.eval()
    total_loss = 0.0
    batches = 0

    with torch.no_grad():

        for batch in loader:

            if batches >= MAX_VALIDATION_BATCHES:
                break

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

            total_loss += outputs.loss.item()
            batches += 1

    model.train()

    if batches == 0:
        return float("nan")

    return total_loss / batches


# ============================================================
# MAIN
# ============================================================

def main():

    if DEVICE != "cuda":
        raise RuntimeError(
            "CUDA GPU not detected. Check your PyTorch installation."
        )

    if not TRAIN_FILE.exists() or not VALIDATION_FILE.exists():
        raise FileNotFoundError(
            "Training or validation dataset not found."
        )

    print("=" * 60)
    print("AI RESEARCH ASSISTANT - DOMAIN ADAPTATION")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Base model: {BASE_MODEL}")

    torch.cuda.empty_cache()

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        use_fast=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    # Datasets
    train_dataset = ArticleDataset(TRAIN_FILE, tokenizer)
    validation_dataset = ArticleDataset(
        VALIDATION_FILE,
        tokenizer,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        collate_fn=lambda batch: collate_batch(
            batch, tokenizer.pad_token_id
        ),
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda batch: collate_batch(
            batch, tokenizer.pad_token_id
        ),
    )

    # Base model
    print("\nLoading base model...")

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        use_kernels=False,
    )

    model.to(DEVICE)
    model.config.use_cache = False

    # LoRA
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        bias="none",
    )

    model = get_peft_model(model, lora_config)

    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        }
    )

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=LEARNING_RATE,
    )

    scaler = torch.amp.GradScaler("cuda")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    best_validation_loss = math.inf

    # Training
    for epoch in range(EPOCHS):

        model.train()
        optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0
        optimizer_steps = 0

        print(f"\n========== EPOCH {epoch + 1}/{EPOCHS} ==========")

        for step, batch in enumerate(train_loader):

            batch = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
            ):
                outputs = model(**batch)
                loss = outputs.loss

            total_loss += loss.item()

            scaled_loss = loss / GRADIENT_ACCUMULATION_STEPS
            scaler.scale(scaled_loss).backward()

            is_update_step = (
                (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0
                or (step + 1) == len(train_loader)
            )

            if is_update_step:

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                scaler.step(optimizer)
                scaler.update()

                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1

            if (step + 1) % 100 == 0:
                avg_loss = total_loss / (step + 1)

                print(
                    f"Epoch {epoch + 1} | "
                    f"Articles: {step + 1}/{len(train_loader)} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"GPU: {torch.cuda.memory_allocated() / 1024**3:.2f} GB"
                )

        train_loss = total_loss / len(train_loader)

        validation_loss = evaluate(
            model,
            validation_loader,
        )

        print(f"\nTrain loss: {train_loss:.4f}")
        print(f"Validation loss: {validation_loss:.4f}")

        # Save best adapter
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss

            model.save_pretrained(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)

            metrics = {
                "base_model": BASE_MODEL,
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "best_validation_loss": best_validation_loss,
            }

            with open(
                OUTPUT_DIR / "training_metrics.json",
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(metrics, file, indent=4)

            print(f"Best adapter saved to: {OUTPUT_DIR}")

    print("\nTraining completed.")
    print(f"Model adapter: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
