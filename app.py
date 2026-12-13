
from flask import Flask, jsonify, request, render_template
from threading import Lock

from src.retriever import SemanticRetriever
from src.generator import ResearchAnswerGenerator


app = Flask(__name__)

# Model instances are initialized only when needed.
retriever = None
generator = None

initialization_lock = Lock()
inference_lock = Lock()


def initialize_assistant():
    global retriever, generator

    if retriever is not None and generator is not None:
        return

    with initialization_lock:
        if retriever is None:
            print("Initializing semantic retriever...")
            retriever = SemanticRetriever()

        if generator is None:
            print("Initializing answer generator...")
            generator = ResearchAnswerGenerator()

    print("AI Research Assistant initialized.")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "application": "AI Research Assistant",
        "assistant_initialized": (
            retriever is not None and generator is not None
        )
    })


@app.route("/api/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    question = data.get("question", "").strip()

    if not question:
        return jsonify({
            "error": "Please provide a research question."
        }), 400

    try:
        initialize_assistant()

        with inference_lock:
            print(f"Research question: {question}")

            # Retrieve relevant scientific articles.
            articles = retriever.search(
                question,
                top_k=5
            )

            # Generate an answer using the fine-tuned model.
            result = generator.generate(
                question,
                articles
            )

        return jsonify({
            "success": True,
            "question": result["question"],
            "answer": result["answer"],
            "sources": result["sources"],
            "model": result["model"]
        })

    except Exception as error:
        app.logger.exception("Error processing research question")

        return jsonify({
            "success": False,
            "error": str(error)
        }), 500


if __name__ == "__main__":
    print("Starting AI Research Assistant...")
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )
