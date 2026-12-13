---
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
pipeline_tag: text-generation
tags:
- artificial-intelligence
- machine-learning
- scientific-literature
- domain-adaptation
- lora
- peft
- transformers
- s2orc
---

# AI Research Assistant – Fine-Tuned Model

## Model Summary

This model is a domain-adapted version of `Qwen/Qwen2.5-0.5B-Instruct`, fine-tuned on scientific literature related to Artificial Intelligence (AI) and Machine Learning (ML).

The model uses Low-Rank Adaptation (LoRA) to adapt the base model to scientific text, with the objective of improving its ability to model terminology, language patterns, and concepts commonly found in AI and ML research papers.

It is part of the **AI Research Assistant** project, an application that combines the fine-tuned model with semantic retrieval and Retrieval-Augmented Generation (RAG) to answer questions about scientific articles.

The fine-tuning process is a domain-adaptation experiment. It does not independently provide reliable access to specific facts from the training articles. The application uses a separate retrieval component to supply relevant article abstracts as context during question answering.

## Model Details

### Model Description

- **Developed by:** AI Research Assistant project
- **Model type:** Causal Language Model with LoRA adapters
- **Base model:** Qwen/Qwen2.5-0.5B-Instruct
- **Domain:** Artificial Intelligence and Machine Learning
- **Language(s):** Primarily English
- **License:** Not independently specified for this adapter. Users should consult the base model's license and applicable dataset terms.
- **Fine-tuned from:** Qwen/Qwen2.5-0.5B-Instruct
- **Fine-tuning method:** Continued causal language modeling / domain adaptation using LoRA
- **Model size:** 0.5B base model parameters; adapter weights are stored separately.

### Model Sources

- **Base model:** https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- **Dataset source:** https://huggingface.co/datasets/sentence-transformers/s2orc
- **Project repository:** Not specified.

## Uses

### Direct Use

The adapter is intended to be loaded together with its original base model.

Potential direct uses include:
- Generating text in the AI and ML scientific domain.
- Modeling scientific terminology and writing patterns.
- Supporting experimentation with domain adaptation of language models.

### Downstream Use

The primary downstream use is the AI Research Assistant application.

The application combines:
1. A semantic retriever based on scientific article embeddings.
2. A vector search index containing 50,000 AI/ML-related scientific articles.
3. The fine-tuned Qwen model, which generates answers using retrieved article abstracts as context.
4. A Flask web interface that displays generated answers and source articles.

The retrieval component provides article-specific context. The fine-tuned model is responsible for generating a natural-language response based on that context.

### Out-of-Scope Use

This model is not intended for:
- Replacing scientific peer review.
- Producing verified scientific conclusions without checking the original sources.
- Providing medical, legal, financial, or other professional advice.
- Generating citations or bibliographic references that have not been verified.
- Being treated as a specialized scientific expert.
- Guaranteeing factual accuracy or completeness.

## Bias, Risks, and Limitations

The model inherits limitations and potential biases from its original base model and training data.

Relevant limitations include:

- **Domain coverage:** Training data focuses on AI and ML literature and does not represent all scientific disciplines.
- **Factual accuracy:** Domain adaptation does not guarantee factual correctness.
- **Knowledge retrieval:** Fine-tuning alone does not guarantee recall of specific facts from individual articles.
- **Hallucinations:** The model may generate plausible but unsupported statements.
- **Context limitations:** The training sequence length was limited to 512 tokens.
- **Language:** The dataset primarily contains English scientific text; performance in other languages has not been independently evaluated.
- **Evaluation scope:** The reported metrics measure language modeling performance, not factual correctness of generated answers.

### Recommendations

Users should:
- Verify important claims against the original scientific articles.
- Use the model through the retrieval-enabled application when asking questions about specific papers.
- Check the cited sources and their abstracts before relying on generated answers.
- Avoid treating generated responses as authoritative scientific evidence.

## How to Get Started with the Model

The adapter must be loaded together with the original base model.

Example using Transformers and PEFT:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model_name = "Qwen/Qwen2.5-0.5B-Instruct"
adapter_path = "models/ai-research-assistant-lora"

tokenizer = AutoTokenizer.from_pretrained(base_model_name)

base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    dtype=torch.float16,
    device_map="auto",
    use_kernels=False
)

model = PeftModel.from_pretrained(
    base_model,
    adapter_path
)

messages = [
    {
        "role": "user",
        "content": "Explain the role of transformers in natural language processing."
    }
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=False
    )

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

The example loads the adapter for direct inference. For article-grounded question answering, use the complete AI Research Assistant application, which retrieves relevant documents and supplies their content to the generator.

## Training Details

### Training Data

The model was fine-tuned using scientific articles collected from the S2ORC dataset:

**Dataset:** `sentence-transformers/s2orc`

**Configuration:** `title-abstract-pair`

The experimental dataset contains 10,000 AI/ML-related scientific articles.

The articles were filtered using the following criteria:
- Title and abstract containing AI/ML-related keywords.
- Abstract containing at least 50 words.
- Non-empty title and abstract.
- Deduplication using SHA-256 hashes.

The dataset was divided into three subsets:

| Split | Number of articles |
|---|---:|
| Training | 8,000 |
| Validation | 1,000 |
| Test | 1,000 |
| **Total** | **10,000** |

The split was performed at the article level using random seed 42.

### Training Procedure

The model was trained using continued causal language modeling for domain adaptation.

Instead of generating synthetic question-answer pairs, the training process used the scientific article text, consisting of titles and abstracts.

LoRA was used to reduce the number of trainable parameters and make fine-tuning feasible on consumer GPU hardware.

#### Preprocessing

The preprocessing pipeline included:
- Loading the collected scientific articles.
- Filtering and normalizing article records.
- Preparing title and abstract text for causal language modeling.
- Tokenizing the text using the base model tokenizer.
- Limiting sequences to 512 tokens.
- Separating training, validation, and test datasets.

#### Training Hyperparameters

| Parameter | Value |
|---|---|
| Base model | Qwen/Qwen2.5-0.5B-Instruct |
| Training method | LoRA |
| Training objective | Causal Language Modeling |
| Number of epochs | 2 |
| Maximum sequence length | 512 |
| Batch size | 1 |
| Gradient accumulation steps | 8 |
| Learning rate | 0.0002 |
| LoRA rank (r) | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| LoRA target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Precision | FP16 |
| Random seed for dataset split | 42 |

#### Training Results

The training and validation losses were:

| Epoch | Training Loss | Validation Loss |
|---|---:|---:|
| 1 | 2.6887 | 2.7477 |
| 2 | 2.5574 | 2.7557 |

The best validation loss was obtained after the first epoch. Therefore, the adapter from epoch 1 was retained as the final model.

#### Speeds, Sizes, Times

- **Training dataset:** 8,000 articles.
- **Validation dataset:** 1,000 articles.
- **Training duration:** Not recorded.
- **Checkpoint size:** Not specified.

## Evaluation

### Testing Data, Factors & Metrics

#### Testing Data

The model was evaluated using the held-out test dataset containing 1,000 scientific articles.

The same test data was used to evaluate both the original base model and the fine-tuned model.

The evaluation covered 154,480 tokens.

#### Factors

The comparison focused on the effect of domain adaptation on scientific text modeling.

Both models were evaluated under the same test conditions.

#### Metrics

The following metrics were used:

- **Test Loss:** Measures the model's prediction error on the test text. Lower values indicate better language modeling performance.
- **Perplexity:** Measures how uncertain the model is when predicting the next token. Lower values indicate better predictive performance.

### Results

| Metric | Base Model | Fine-Tuned Model |
|---|---:|---:|
| Test Loss | 2.9062 | 2.6473 |
| Perplexity | 18.2869 | 14.1164 |

**Test loss improvement:** 8.91%.

**Perplexity reduction:** Approximately 22.81% relative to the base model.

The results indicate that domain adaptation improved the model's language modeling performance on the held-out AI/ML scientific text dataset.

These metrics do not independently establish improved factual accuracy or question-answering reliability.

### Qualitative Question-Answering Evaluation

An additional qualitative evaluation compared the base and fine-tuned models on 20 scientific articles selected from the test dataset.

Five question categories were used for each article:

1. Research problem.
2. Research objective.
3. Methodology.
4. Contributions.
5. Results and conclusions.

This resulted in:
- 100 generated answers from the base model.
- 100 generated answers from the fine-tuned model.
- 200 answers in total.

Both models received the same article title, abstract, and question. Greedy decoding was used for the comparison.

The evaluation completed successfully for all 100 questions per model.

The fine-tuned model generated shorter answers on average:

| Model | Average Answer Length |
|---|---:|
| Base Model | 64.6 words |
| Fine-Tuned Model | 50.1 words |

This observation suggests that the fine-tuned model produced more concise responses in this evaluation.

A formal human evaluation of factual correctness, completeness, and faithfulness was not performed. Therefore, the results should not be interpreted as proof that the fine-tuned model provides more accurate answers.

## Model Examination

The model was examined through:
- Training and validation loss monitoring.
- Test loss and perplexity comparison.
- Qualitative question-answering comparison.
- Integration into a retrieval-augmented question-answering application.

The evaluation artifacts are stored in the project's `results/` directory.

## Environmental Impact

Environmental impact and carbon emissions were not measured during this experiment.

- **Hardware Type:** NVIDIA GeForce GTX 1660, 6 GB VRAM.
- **Hours used:** Not recorded.
- **Cloud Provider:** None specified; training was performed locally.
- **Compute Region:** Not applicable / not recorded.
- **Carbon Emitted:** Not measured.

## Technical Specifications

### Model Architecture and Objective

The project uses the Qwen2.5-0.5B-Instruct architecture with a LoRA adapter.

The training objective was causal language modeling, using scientific article titles and abstracts.

The adapter modifies selected attention and feed-forward projection modules:

- q_proj
- k_proj
- v_proj
- o_proj
- gate_proj
- up_proj
- down_proj

The adapter is stored separately from the original base model.

### Compute Infrastructure

#### Hardware

- **GPU:** NVIDIA GeForce GTX 1660.
- **VRAM:** 6 GB.
- **Execution environment:** Local Windows machine.

#### Software

| Component | Version |
|---|---|
| Python | 3.11.9 |
| PyTorch | 2.14.1+cu126 |
| Transformers | 5.25.0 |
| PEFT | 0.22.0 |
| TRL | 1.19.0 |
| Datasets | 5.2.0 |
| bitsandbytes | 0.50.2 |

The training pipeline used PyTorch and PEFT for LoRA-based fine-tuning.

## Citation

This model is part of the AI Research Assistant academic project.

No separate research paper or publication has been associated with this adapter.

### Base Model Citation

Please refer to the original Qwen2.5 model documentation and citation information:

https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct

### Dataset Citation

Please refer to the S2ORC dataset documentation:

https://huggingface.co/datasets/sentence-transformers/s2orc

## Glossary

- **Fine-tuning:** Additional training of a pretrained model to adapt it to a particular domain or task.
- **Domain Adaptation:** Adjusting a model to better represent the language and characteristics of a specific domain.
- **LoRA:** Low-Rank Adaptation, a parameter-efficient fine-tuning technique that trains additional low-rank matrices instead of updating all original model parameters.
- **Causal Language Modeling:** A training objective in which the model predicts the next token based on preceding tokens.
- **Perplexity:** A metric representing the model's uncertainty when predicting a sequence of tokens.
- **RAG:** Retrieval-Augmented Generation, a method that combines document retrieval with language model generation.
- **Embedding:** A numerical vector representation of text used to measure semantic similarity.

## More Information

The fine-tuned adapter is one component of the AI Research Assistant project.

The complete application includes:
- Scientific article collection and preprocessing.
- Domain-adaptive fine-tuning.
- Semantic embedding generation.
- A NumPy-based vector search index.
- Retrieval-Augmented Generation.
- Flask API and web interface.
- Model evaluation and comparison.

The retrieval collection contains 50,000 AI/ML-related scientific articles and is separate from the 10,000-article experimental fine-tuning dataset.

The project uses the retrieval component to provide relevant scientific article abstracts as context for generated answers.

## Model Card Authors

AI Research Assistant project.

## Model Card Contact

Not specified.

### Framework Versions

- PEFT 0.22.0
- Transformers 5.25.0
- PyTorch 2.14.1+cu126
