const questionForm = document.getElementById("question-form");
const questionInput = document.getElementById("question-input");
const askButton = document.getElementById("ask-button");
const buttonLabel = document.getElementById("button-label");

const loadingSection = document.getElementById("loading-section");
const errorSection = document.getElementById("error-section");
const errorMessage = document.getElementById("error-message");
const resultsSection = document.getElementById("results-section");

const resultQuestion = document.getElementById("result-question");
const answerContent = document.getElementById("answer-content");
const sourcesList = document.getElementById("sources-list");
const sourceCount = document.getElementById("source-count");
const modelName = document.getElementById("model-name");

function setLoading(isLoading) {
    askButton.disabled = isLoading;
    questionInput.disabled = isLoading;
    buttonLabel.textContent = isLoading ? "Researching..." : "Ask AI";
    loadingSection.classList.toggle("hidden", !isLoading);
}

function showError(message) {
    errorMessage.textContent = message;
    errorSection.classList.remove("hidden");
}

function appendTextWithCitations(container, text) {
    // Render citations as safe text nodes and interactive reference chips.
    const citationPattern = /\[Source\s+(\d+)\]/gi;
    let lastIndex = 0;
    let match;

    while ((match = citationPattern.exec(text)) !== null) {
        container.appendChild(
            document.createTextNode(text.slice(lastIndex, match.index))
        );

        const sourceNumber = Number(match[1]);
        const citation = document.createElement("button");
        citation.type = "button";
        citation.className = "citation-chip";
        citation.textContent = `[${sourceNumber}]`;
        citation.setAttribute("aria-label", `Go to source ${sourceNumber}`);
        citation.addEventListener("click", () => {
            const target = document.getElementById(`source-${sourceNumber}`);
            if (target) {
                target.scrollIntoView({ behavior: "smooth", block: "center" });
                target.classList.add("source-highlight");
                window.setTimeout(() => target.classList.remove("source-highlight"), 1500);
            }
        });
        container.appendChild(citation);
        lastIndex = citationPattern.lastIndex;
    }

    container.appendChild(document.createTextNode(text.slice(lastIndex)));
}

function renderAnswer(answer) {
    answerContent.replaceChildren();

    const blocks = String(answer || "")
        .split(/\n+/)
        .map(text => text.trim())
        .filter(Boolean);

    blocks.forEach(text => {
        // Support simple generated bullet lists without interpreting HTML.
        const isBullet = /^[-•*]\s+/.test(text);
        const content = isBullet ? text.replace(/^[-•*]\s+/, "") : text;
        const element = document.createElement(isBullet ? "div" : "p");

        if (isBullet) element.className = "answer-bullet";
        appendTextWithCitations(element, content);
        answerContent.appendChild(element);
    });

    if (!blocks.length) {
        const empty = document.createElement("p");
        empty.textContent = "No answer text was generated.";
        answerContent.appendChild(empty);
    }
}

function renderSources(sources) {
    sourcesList.replaceChildren();
    sourceCount.textContent = `${sources.length} articles`;

    sources.forEach(source => {
        const position = Number(source.position);
        const card = document.createElement("article");
        card.className = "source-card";
        card.id = `source-${position}`;

        const top = document.createElement("div");
        top.className = "source-top";

        const number = document.createElement("div");
        number.className = "source-number";
        number.textContent = `[${position}]`;

        const info = document.createElement("div");
        info.className = "source-info";

        const title = document.createElement("h3");
        title.textContent = source.title || "Untitled article";

        const meta = document.createElement("div");
        meta.className = "source-meta";

        const score = document.createElement("span");
        score.className = "source-score";
        if (typeof source.score === "number" && Number.isFinite(source.score)) {
            score.textContent = `Similarity score: ${source.score.toFixed(4)}`;
        } else {
            score.textContent = "Similarity unavailable";
        }

        const reference = document.createElement("span");
        reference.className = "source-reference-label";
        reference.textContent = `Source ${position}`;

        meta.append(score, reference);
        info.append(title, meta);
        top.append(number, info);
        card.appendChild(top);

        const abstract = document.createElement("p");
        abstract.className = "source-abstract";
        abstract.textContent = source.abstract || "Abstract unavailable for this article.";

        const details = document.createElement("details");
        details.className = "source-details";
        const summary = document.createElement("summary");
        summary.textContent = "Read abstract";
        details.append(summary, abstract);
        card.appendChild(details);

        const articleId = document.createElement("div");
        articleId.className = "source-id";
        articleId.textContent = `Article ID: ${source.article_id || "Unavailable"}`;
        card.appendChild(articleId);

        sourcesList.appendChild(card);
    });
}

async function askQuestion(question) {
    if (!question.trim()) {
        showError("Please enter a research question.");
        return;
    }

    errorSection.classList.add("hidden");
    resultsSection.classList.add("hidden");
    setLoading(true);

    try {
        const response = await fetch("/api/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ question: question.trim() })
        });

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(data.error || "Unable to process your question.");
        }

        resultQuestion.textContent = data.question || question;
        modelName.textContent = data.model || "Fine-tuned Qwen model";
        renderAnswer(data.answer);
        renderSources(data.sources || []);

        resultsSection.classList.remove("hidden");
        resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (error) {
        showError(error.message || "An unexpected error occurred.");
    } finally {
        setLoading(false);
    }
}

questionForm.addEventListener("submit", event => {
    event.preventDefault();
    askQuestion(questionInput.value);
});

document.querySelectorAll(".suggestion-chip").forEach(button => {
    button.addEventListener("click", () => {
        const question = button.dataset.question || "";
        questionInput.value = question;
        askQuestion(question);
    });
});

questionInput.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        questionForm.requestSubmit();
    }
});
