# AI Research Assistant

## Project Overview

**AI Research Assistant** is a Flask-based scientific question-answering application focused on Artificial Intelligence and Machine Learning literature. It combines a LoRA-fine-tuned language model with semantic retrieval over scientific article abstracts.

### Problem

Searching scientific papers by exact keywords may miss documents that use different terminology. In addition, a language model may answer without direct access to relevant sources. This project addresses those problems with a two-part workflow: retrieve relevant S2ORC articles semantically and provide their abstracts as context to the response generator.

### Objectives

- Collect and prepare AI/ML-related scientific literature from S2ORC.
- Create an experimental title-and-abstract dataset for continued language-model training.
- Fine-tune `Qwen/Qwen2.5-0.5B-Instruct` with LoRA for domain adaptation.
- Generate 384-dimensional embeddings for a separate 50,000-article retrieval collection.
- Retrieve the five most relevant articles for a user's question.
- Generate an article-grounded answer and expose supporting sources through a Flask interface.

### Main Features

- Semantic search over 50,000 scientific articles.
- Retrieval-Augmented Generation (RAG) with inline `[Source N]` citations.
- A fine-tuned Qwen LoRA adapter for natural-language response generation.
- A JSON API and browser interface.
- Source cards with titles, article IDs, similarity scores, and expandable abstracts.
- Quantitative and qualitative evaluation artifacts.

## Project Architecture

```mermaid
flowchart LR
    A[S2ORC title-abstract-pair data] --> B[Collection and filtering]
    B --> C[10,000-article experimental dataset]
    C --> D[Clean, deduplicate, and split 80/10/10]
    D --> E[Qwen2.5-0.5B-Instruct]
    E --> F[LoRA domain adaptation]

    B --> G[50,000-article retrieval collection]
    G --> H[all-MiniLM-L6-v2 embeddings]
    H --> I[384-dimensional NumPy matrix]
    I --> J[SemanticRetriever]

    K[User question] --> J
    J -->|Top 5 articles| L[ResearchAnswerGenerator]
    F --> L
    L --> M[Answer with Source citations]
    M --> N[Flask interface and /api/ask]
```

The complete runtime flow is:

1. Scientific records are obtained from the S2ORC `title-abstract-pair` dataset.
2. The experimental dataset is cleaned, categorized, deduplicated, and divided into training, validation, and test sets.
3. `Qwen/Qwen2.5-0.5B-Instruct` is adapted with LoRA using article titles and abstracts.
4. Titles and abstracts from the separate 50,000-record retrieval collection are encoded with `sentence-transformers/all-MiniLM-L6-v2`.
5. The resulting vectors and metadata are stored in a NumPy/Numpy JSONL index.
6. A user question is encoded and compared against the indexed vectors.
7. The Top 5 articles are supplied to the generator as source context.
8. The fine-tuned model generates an answer and the Flask UI renders inline citations and source details.

## Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Primary implementation language |
| PyTorch | Model loading, training, and inference |
| Hugging Face Transformers | Qwen tokenizer and causal language model |
| PEFT | LoRA adapter configuration and loading |
| Sentence Transformers | `all-MiniLM-L6-v2` embedding generation and query encoding |
| NumPy | Embedding matrix and similarity search |
| Flask | Web interface and REST API |
| Hugging Face Hub | Dataset and model access |
| PyArrow | Reading S2ORC Parquet shards |
| Hugging Face Datasets | Dataset exploration and notebook workflow |
| `json-repair` | Repairing JSON text generated in the SFT dataset script |
| Accelerate | Model loading support used by the scripts |
| pytest | Testing dependency; no test suite is currently present in the repository structure |

The application does not use FAISS in the current implementation. It uses a NumPy embedding matrix and NumPy similarity calculations.

## Dataset

### S2ORC Source

Both datasets are derived from S2ORC data exposed by the Hugging Face dataset repository:

- Dataset repository: https://huggingface.co/datasets/sentence-transformers/s2orc
- Configuration: `title-abstract-pair`
- Data source label: `S2ORC`

### Experimental Domain-Adaptation Dataset

The experimental dataset contains 10,000 AI/ML-related scientific articles:

| Split | Articles |
|---|---:|
| Training | 8,000 |
| Validation | 1,000 |
| Test | 1,000 |
| **Total** | **10,000** |

The repository contains:

- `data/raw/s2orc_ai_ml_10000.jsonl`
- `data/processed/train.jsonl`
- `data/processed/validation.jsonl`
- `data/processed/test.jsonl`

The 10,000 raw records are present in the repository, but a script that separately collects these exact 10,000 records is not included in the current source tree.

Preparation in `src/data_processing.py` includes:

- Whitespace and line-break normalization.
- Rejection of records without a title or abstract.
- Rejection of abstracts with fewer than 50 words.
- Removal of duplicate article IDs.
- Generation of a SHA-256 article ID when an ID is unavailable.
- Assignment of AI/ML categories using keyword lists.
- Calculation of abstract word count.
- Article-level shuffling with random seed 42.
- 80% training, 10% validation, and 10% test split.

### Retrieval Collection

The retrieval collection is separate from the 10,000-article experimental dataset:

- File: `data/retrieval/s2orc_retrieval_50000.jsonl`
- Collection size: 50,000 articles
- Embeddings: `indexes/numpy/s2orc_50000_embeddings.npy`
- Metadata: `indexes/numpy/s2orc_50000_metadata.jsonl`

`src/collect_s2orc.py` collects up to 50,000 records from S2ORC Parquet shards. It filters records by:

- Non-empty title and abstract.
- At least 50 words in the abstract.
- AI/ML keywords in both the title and abstract.
- SHA-256 deduplication based on title and abstract.

The 50,000-article collection is used for retrieval at application runtime. It is not the 10,000-article fine-tuning dataset. Keeping these datasets separate prevents the retrieval index from being described as a training split, and prevents the fine-tuning split from being described as the complete application knowledge collection.

## Fine-Tuning

### Model and Training Objective

- Base model: `Qwen/Qwen2.5-0.5B-Instruct`
- Method: Low-Rank Adaptation (LoRA)
- Training task: causal language modeling
- Role: continued language-model domain adaptation

The training input was constructed from scientific article text in the form:

```text
Title: <article title>
Abstract: <article abstract>
```

The domain-adaptation process used titles and abstracts from the 8,000-article training split. It was **not** trained with synthetic question-answer pairs. The 1,000-article validation split and 1,000-article test split were used for evaluation and model selection.

### Real Hyperparameters

| Parameter | Value |
|---|---:|
| Epochs | 2 |
| Learning rate | 2e-4 |
| Batch size | 1 |
| Gradient accumulation steps | 8 |
| Maximum sequence length | 512 tokens |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Precision | FP16 |
| Dataset split seed | 42 |
| Gradient clipping max norm | 1.0 |

The adapter configuration was retained in `models/ai-research-assistant-lora/adapter_config.json`.

LoRA was selected to update only a low-rank set of trainable parameters while preserving the original 0.5B base model weights. This reduces storage and makes domain adaptation more practical on the locally documented GTX 1660 GPU with 6 GB VRAM.

Training metrics from the adapter indicate:

| Epoch | Training Loss | Validation Loss |
|---:|---:|---:|
| 1 | 2.6887 | 2.7477 |
| 2 | 2.5574 | 2.7557 |

The second epoch produced a higher validation loss, so epoch 1 was retained as the best checkpoint according to the saved training metrics.

## RAG and Semantic Retrieval

### Embedding Model

The retrieval component uses:

- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Embedding dimension: 384
- Maximum sequence length used during indexing: 256 tokens
- Indexing batch size: 32
- Embeddings: normalized floating-point NumPy vectors

During index construction, each article is converted to:

```text
Title: <title>
Abstract: <abstract>
```

The embeddings and article metadata are aligned by row. The repository index contains 50,000 metadata records and a 50,000-row NumPy embedding matrix.

### Search and Retrieval

`SemanticRetriever` encodes the input query with the embedding model and normalizes it. It computes similarity using the matrix-vector dot product:

```python
similarities = self.embeddings @ query_embedding
```

Because embeddings are normalized, the dot product provides cosine-like similarity. NumPy is used to select and rank candidate indices.

The application requests the Top 5 articles:

```python
articles = retriever.search(question, top_k=5)
```

### Answer Generation

`ResearchAnswerGenerator`:

1. Places the Top 5 articles into numbered source blocks.
2. Truncates each abstract to 1,800 characters.
3. Builds a system prompt requiring factual claims to come only from the supplied abstracts.
4. Sends the question and context to the fine-tuned model.
5. Limits the input prompt to 3,072 tokens and generated output to 400 new tokens.
6. Uses greedy decoding with a repetition penalty of 1.1.

The prompt asks the model to cite factual statements with `[Source N]`. The Flask UI converts these source references into interactive citation chips that scroll to the matching article card.

Each source returned to the client contains:

- Source position.
- Article ID.
- Title.
- Abstract, truncated to 1,800 characters for context.
- Similarity score.

## Model Evaluation

### Quantitative Test Evaluation

The held-out test set contained 1,000 articles and 154,480 evaluated tokens. Both models were tested under the same conditions.

| Metric | Base Model | Fine-Tuned Model |
|---|---:|---:|
| Test Loss | 2.9062 | 2.6473 |
| Perplexity | 18.2869 | 14.1164 |
| Test articles | 1,000 | 1,000 |
| Test tokens | 154,480 | 154,480 |

**Test loss improvement:** 8.91%.

The lower test loss and perplexity indicate improved next-token prediction on the held-out AI/ML scientific text. They do **not** independently prove greater factual accuracy, completeness, or answer quality.

### Qualitative QA Comparison

The additional qualitative evaluation used:

- 20 scientific articles selected from the test dataset.
- 5 question categories per article.
- 100 generated answers per model.
- 200 answers in total.
- Greedy decoding for both models.

The five question categories were research problem, research objective, methodology, contributions, and results/conclusions.

| Model | Average answer length |
|---|---:|
| Base | 64.6 words |
| Fine-tuned | 50.1 words |

The fine-tuned model generated shorter answers on average in this comparison. No formal human evaluation of factual correctness, completeness, or faithfulness was performed. The result therefore does not establish that fine-tuning improved factual accuracy or overall answer quality.

The evaluation artifacts are stored in `results/`:

- `model_comparison.json`
- `qa_base.jsonl`
- `qa_finetuned.jsonl`
- `qa_comparison.jsonl`

## Project Structure

```text
AI-Research-Assistant/
├── app.py
├── requirements.txt
├── README.md
├── templates/
│   └── index.html
├── static/
│   ├── css/
│   │   └── styles.css
│   └── js/
│       └── app.js
├── src/
│   ├── collect_s2orc.py
│   ├── data_processing.py
│   ├── build_index.py
│   ├── retriever.py
│   ├── generator.py
│   ├── train_domain_adaptation.py
│   ├── evaluate_models.py
│   ├── evaluate_qa.py
│   └── generate_sft_dataset.py
├── data/
│   ├── raw/
│   │   └── s2orc_ai_ml_10000.jsonl
│   ├── processed/
│   │   ├── train.jsonl
│   │   ├── validation.jsonl
│   │   └── test.jsonl
│   └── retrieval/
│       └── s2orc_retrieval_50000.jsonl
├── indexes/
│   └── numpy/
│       ├── s2orc_50000_embeddings.npy
│       └── s2orc_50000_metadata.jsonl
├── models/
│   └── ai-research-assistant-lora/
│       ├── adapter_config.json
│       ├── adapter_model.safetensors
│       ├── chat_template.jinja
│       ├── README.md
│       ├── tokenizer_config.json
│       ├── tokenizer.json
│       └── training_metrics.json
└── results/
    ├── model_comparison.json
    ├── qa_base.jsonl
    ├── qa_finetuned.jsonl
    └── qa_comparison.jsonl
```

### Main File Responsibilities

| Path | Responsibility |
|---|---|
| `app.py` | Flask application, lazy model initialization, health endpoint, and RAG API |
| `templates/index.html` | Browser application layout |
| `static/js/app.js` | API calls, answer rendering, source cards, and citation navigation |
| `static/css/styles.css` | Application styling |
| `src/collect_s2orc.py` | Collect the 50,000-article retrieval JSONL from S2ORC Parquet files |
| `src/data_processing.py` | Clean, categorize, deduplicate, and split the 10,000-article experimental dataset |
| `src/build_index.py` | Generate 384-dimensional embeddings and save the NumPy index |
| `src/retriever.py` | Encode queries and rank the Top 5 articles with NumPy |
| `src/generator.py` | Load the LoRA adapter and generate source-grounded answers |
| `src/train_domain_adaptation.py` | Train the LoRA domain adapter |
| `src/evaluate_models.py` | Compare test loss and perplexity |
| `src/evaluate_qa.py` | Generate and compare qualitative QA answers |
| `src/generate_sft_dataset.py` | Generate SFT-style question-answer examples with a separate Qwen model |

## Installation and Setup

### Prerequisites

- Windows with PowerShell.
- Python 3; the exact supported Python version is not explicitly documented in the repository.
- An NVIDIA GPU is required by `src/train_domain_adaptation.py` and `src/evaluate_models.py`.
- Application inference can run on CPU or CUDA; `app.py` and `src/generator.py` select CUDA when available and CPU otherwise.
- The retriever currently requests CUDA explicitly in `SemanticRetriever`; a CUDA environment is the direct implementation assumption for that class.

### Create and Activate a Virtual Environment

From the project root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If script execution is disabled by PowerShell policy, activate it only for the current process:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

The repository's dependency file includes PyTorch, Transformers, PEFT, Accelerate, Sentence Transformers, NumPy, Hugging Face Hub, Datasets, PyArrow, `json-repair`, Flask, and testing dependencies.

## Running the Application

Start the Flask application from the project root:

```powershell
python app.py
```

The server is configured to listen on:

```text
http://127.0.0.1:5000
```

Model and index initialization is lazy: the first `/api/ask` request initializes the retriever and generator.

### Browser Interface

1. Open `http://127.0.0.1:5000/`.
2. Enter a question in the research question field.
3. Submit the question with **Ask AI** or press Enter.
4. Review the generated answer and inline citations.
5. Expand the retrieved source cards to read their abstracts.

### Health Check

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/health"
```

Example response:

```json
{
  "status": "ok",
  "application": "AI Research Assistant",
  "assistant_initialized": false
}
```

The `assistant_initialized` field becomes `true` after both the retriever and generator have initialized successfully.

## API Reference

### `GET /`

Returns the HTML application interface.

**Example:**

```text
http://127.0.0.1:5000/
```

### `GET /api/health`

Reports application status and whether the assistant components are initialized.

**Example:**

```powershell
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:5000/api/health"
```

**Response:**

```json
{
  "status": "ok",
  "application": "AI Research Assistant",
  "assistant_initialized": true
}
```

### `POST /api/ask`

Runs semantic retrieval and generates an answer.

**Request body:**

| Field | Type | Required | Description |
|---|---|---|---|
| `question` | string | Yes | Research question sent to retrieval and generation |

**PowerShell example:**

```powershell
$body = @{
  question = "How are transformers used in natural language processing?"
} | ConvertTo-Json

Invoke-RestMethod `
  -Method Post `
  -Uri "http://127.0.0.1:5000/api/ask" `
  -ContentType "application/json" `
  -Body $body
```

**Successful response:**

```json
{
  "success": true,
  "question": "How are transformers used in natural language processing?",
  "answer": "The generated answer with source citations.",
  "sources": [
    {
      "position": 1,
      "article_id": "example_article_id",
      "title": "Example article title",
      "abstract": "Example abstract text",
      "score": 0.8123
    }
  ],
  "model": "Qwen2.5-0.5B-Instruct + LoRA"
}
```

**Missing or empty question:**

```json
{
  "error": "Please provide a research question."
}
```

HTTP status: `400`.

**Processing error:**

```json
{
  "success": false,
  "error": "Error description"
}
```

HTTP status: `500`.

## Results and Screenshots

A screenshot section can be added here in a future project revision. The repository does not currently contain confirmed application screenshots, so no image files or screenshot paths are referenced.

Potential artifacts to document in future screenshots include:

- The browser search interface.
- A generated answer with inline citations.
- Retrieved source cards and similarity scores.
- Health-check output.

## Limitations and Future Improvements

### Known Limitations

- The fine-tuning improvement is measured by test loss and perplexity, not by a formal factual-accuracy benchmark.
- No formal human evaluation of citation faithfulness or answer correctness was performed.
- The retrieval collection is limited to articles that passed AI/ML and abstract-length filters.
- Retrieval uses article abstracts rather than full paper text.
- The generator can hallucinate even when given retrieved context; source verification remains necessary.
- The retriever implementation explicitly requests CUDA in `src/retriever.py`.
- Training duration and full hardware timing are not recorded.
- The exact license for the LoRA adapter is not specified; the base model and dataset terms must be consulted separately.
- The repository does not contain a confirmed test suite, despite including pytest in `requirements.txt`.

### Proposed Future Improvements

The following items are proposals, not existing features:

- Add formal factuality, faithfulness, completeness, and citation-quality evaluation.
- Add a reranking stage after initial retrieval.
- Evaluate the retrieval component with relevance judgments.
- Add full-text retrieval or configurable context windows where legal and technically feasible.
- Make embedding model device selection configurable instead of requesting CUDA directly.
- Persist experiment metadata, training duration, and hardware timing consistently.
- Add automated unit and integration tests.
- Add version pinning for dependencies that are currently unpinned.
- Add confirmed application screenshots and deployment documentation.

## Model Card

Technical documentation for the LoRA adapter is maintained in:

- [`models/ai-research-assistant-lora/README.md`](models/ai-research-assistant-lora/README.md)

It covers the base model, adapter configuration, training data, hyperparameters, evaluation limitations, intended use, and out-of-scope use.

## License and Acknowledgments

A project license is not specified in the repository. No license is inferred or claimed here.

### Acknowledgments

- [Qwen](https://huggingface.co/Qwen) and the [Qwen2.5-0.5B-Instruct model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
- [S2ORC](https://github.com/allenai/s2orc) and the [sentence-transformers S2ORC dataset](https://huggingface.co/datasets/sentence-transformers/s2orc).
- [PyTorch](https://pytorch.org/).
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/index).
- [Hugging Face PEFT](https://huggingface.co/docs/peft/index).
- [Sentence Transformers](https://sbert.net/).
- [NumPy](https://numpy.org/).
- [Flask](https://flask.palletsprojects.com/).
