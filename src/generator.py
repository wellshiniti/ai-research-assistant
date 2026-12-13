
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_DIR = Path(__file__).resolve().parent.parent

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = BASE_DIR / "models" / "ai-research-assistant-lora"

MAX_INPUT_TOKENS = 3072
MAX_NEW_TOKENS = 400
MAX_ABSTRACT_CHARS = 1800


class ResearchAnswerGenerator:
    def __init__(self):
        if not ADAPTER_DIR.exists():
            raise FileNotFoundError(
                f"LoRA adapter not found: {ADAPTER_DIR}"
            )

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

        print(f"Loading model on {self.device}...")

        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            dtype=self.dtype,
            use_kernels=False,
        )

        self.model = PeftModel.from_pretrained(
            base_model,
            str(ADAPTER_DIR),
        )

        self.model.to(self.device)
        self.model.eval()

        print("Fine-tuned model ready.")

    def _build_context(self, articles):
        context_parts = []
        sources = []

        for position, article in enumerate(articles, start=1):
            title = article.get("title", "Untitled")
            abstract = article.get("abstract", "")
            article_id = article.get("article_id", "Unknown")
            score = article.get("score")

            abstract = abstract[:MAX_ABSTRACT_CHARS]

            context_parts.append(
                f"[Source {position}]\n"
                f"Title: {title}\n"
                f"Article ID: {article_id}\n"
                f"Abstract: {abstract}"
            )

            sources.append({
                "position": position,
                "article_id": article_id,
                "title": title,
                "abstract": abstract,
                "score": score,
            })

        return "\n\n".join(context_parts), sources

    def generate(self, question, articles):
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not articles:
            raise ValueError("No articles were provided as context.")

        context, sources = self._build_context(articles)

        system_message = (
            "You are an AI research assistant specialized in "
            "Artificial Intelligence and Machine Learning.\n\n"
            "Answer the user's question using the scientific article "
            "abstracts provided in the context.\n\n"
            "Rules:\n"
            "1. Base factual claims on the provided sources.\n"
            "2. Do not invent research findings, methods, or conclusions.\n"
            "3. If the context does not contain enough information, "
            "explicitly say so.\n"
            "4. Add an inline citation such as [Source 1] to every factual "
            "sentence supported by an article. Place the citation at the end "
            "of that sentence.\n"
            "5. Use only source numbers that exist in the supplied context. "
            "Each citation must support the sentence it follows.\\n"
            "6. If sources disagree or provide different details, describe "
            "the distinction instead of combining them into one claim.\n"
            "7. If the abstracts do not support an answer, say what is missing "
            "rather than guessing.\\n"
            "8. Keep the answer structured and concise, using short paragraphs "
            "or bullets when useful."
        )

        user_message = (
            f"Research question:\n{question.strip()}\n\n"
            f"Scientific article context:\n{context}\n\n"
            "Answer the research question based only on the context above. "
            "Cite each factual statement immediately with its supporting "
            "[Source N] reference. Do not add a bibliography paragraph; "
            "the application displays the retrieved references separately."
        )

        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_INPUT_TOKENS,
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        input_length = inputs["input_ids"].shape[1]
        generated_tokens = output[0][input_length:]

        answer = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        ).strip()

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "model": "Qwen2.5-0.5B-Instruct + LoRA",
        }


if __name__ == "__main__":
    from retriever import SemanticRetriever

    print("Initializing AI Research Assistant...")

    retriever = SemanticRetriever()
    generator = ResearchAnswerGenerator()

    print("\nAI Research Assistant ready.")

    while True:
        question = input("\nResearch question (or 'exit'): ").strip()

        if question.lower() == "exit":
            break

        try:
            print("\nSearching scientific articles...")

            articles = retriever.search(
                question,
                top_k=5,
            )

            print("Generating answer...\n")

            result = generator.generate(
                question,
                articles,
            )

            print("=" * 70)
            print("ANSWER")
            print("=" * 70)
            print(result["answer"])

            print("\n" + "=" * 70)
            print("REFERENCES")
            print("=" * 70)

            for source in result["sources"]:
                print(
                    f"\n[{source['position']}] {source['title']}"
                )
                print(f"Article ID: {source['article_id']}")
                print(f"Similarity: {source['score']:.4f}")

            print("\n" + "=" * 70)

        except Exception as error:
            print(f"\nError: {error}")
