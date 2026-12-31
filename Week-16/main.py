from common import *
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn


# Retrieve relevant chunks using sentence embeddings
def retrieve_from_chunks(query, chunks, k=3):

    if not chunks:
        return []

    texts = [item["text"] for item in chunks]

    vectors = embedding_model.encode(
        texts,
        normalize_embeddings=True
    )

    query_vector = embedding_model.encode(
        [query],
        normalize_embeddings=True
    )[0]

    scores = np.dot(vectors, query_vector)

    indexes = np.argsort(scores)[::-1][:k]

    return [chunks[i] for i in indexes]


# Prepare context and citation labels
def make_context(results):

    context_parts = []
    citations = []

    for number, item in enumerate(results, start=1):

        label = f"[{number}]"

        context_parts.append(
            f"{label} {item['text']}"
        )

        citations.append({
            "citation": label,
            "source": item["source"],
            "chunk_number": item["chunk_number"]
        })

    return "\n\n".join(context_parts), citations


# Generate an answer using Ollama
def generate_grounded_answer(question, context):

    prompt = f"""
Answer the question using only the context below.

If the answer is not available, say:
"I could not find this information in the course material."

Do not add outside facts.
Add citation labels such as [1] after claims.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    try:

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False
            },
            timeout=90
        )

        response.raise_for_status()

        return response.json().get("response", "").strip()

    except Exception:

        if not context:
            return "I could not find this information in the course material."

        return (
            "Local Ollama was not available. "
            "Here is the retrieved course material:\n" + context
        )


# Complete RAG pipeline
def rag_answer(question, k=3):

    chunks = prepare_chunks()

    results = retrieve_from_chunks(
        question,
        chunks,
        k=k
    )

    context, citations = make_context(results)

    if not results:

        return {
            "question": question,
            "answer": "No course material was found.",
            "citations": []
        }

    answer = generate_grounded_answer(
        question,
        context
    )

    return {
        "question": question,
        "answer": answer,
        "citations": citations
    }


# Create FastAPI application
app = FastAPI(
    title="Course Material RAG API",
    description="RAG API with source citations",
    version="1.0"
)


# Request structure
class QuestionRequest(BaseModel):

    question: str
    k: int = 3


# API endpoint
@app.post("/ask")
def ask_question(request: QuestionRequest):

    return rag_answer(
        request.question,
        k=max(1, min(request.k, 10))
    )


# Run the API
if __name__ == "__main__":

    print("Starting Course Material RAG API...")

    print("API: http://127.0.0.1:8000")

    print("Swagger UI: http://127.0.0.1:8000/docs")

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
    