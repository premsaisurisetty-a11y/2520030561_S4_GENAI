import os
import re
import time
import uuid
from pathlib import Path

import numpy as np
import requests
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
import chromadb

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DATABASE = "course_rag_lab"
MONGO_COLLECTION = "course_chunks"

MODEL_NAME = "all-MiniLM-L6-v2"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# One model is used for creating and searching embeddings.
print("Loading sentence-transformer model...")
embedding_model = SentenceTransformer(MODEL_NAME)


def load_documents():
    """Read every .txt file in the data folder."""
    documents = []
    for file_path in DATA_DIR.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")
        documents.append({"source": file_path.name, "text": text})
    return documents


def clean_text(text):
    """Remove extra spaces and unwanted line breaks."""
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_into_chunks(text, chunk_size=120, overlap=30):
    """Split text into word chunks. The overlap keeps context between chunks."""
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        if end >= len(words):
            break
        start = end - overlap

    return chunks


def prepare_chunks(chunk_size=120, overlap=30):
    """Load, clean, add metadata and split documents into chunks."""
    all_chunks = []

    for document in load_documents():
        cleaned = clean_text(document["text"])
        pieces = split_into_chunks(cleaned, chunk_size, overlap)

        for number, piece in enumerate(pieces):
            all_chunks.append({
                "id": str(uuid.uuid4()),
                "source": document["source"],
                "chunk_number": number,
                "text": piece
            })

    return all_chunks


def save_chunks_to_mongodb(chunks):
    """Store chunk text and metadata in MongoDB."""
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
        client.admin.command("ping")
        collection = client[MONGO_DATABASE][MONGO_COLLECTION]
        collection.delete_many({})
        if chunks:
            collection.insert_many(chunks)
        client.close()
        print(f"Saved {len(chunks)} chunks in MongoDB.")
    except Exception as error:
        print("\nMongoDB connection failed.")
        print("Start MongoDB and try again.")
        print("Details:", error)


def read_chunks_from_mongodb():
    """Read chunks from MongoDB."""
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
    collection = client[MONGO_DATABASE][MONGO_COLLECTION]
    chunks = list(collection.find({}, {"_id": 0}))
    client.close()
    return chunks


def create_chroma_collection(chunks, collection_name="course_material"):
    """Create a persistent Chroma collection and add document embeddings."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Delete the old collection so the experiment starts cleanly.
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    if chunks:
        texts = [item["text"] for item in chunks]
        vectors = embedding_model.encode(
            texts, normalize_embeddings=True
        ).tolist()

        collection.add(
            ids=[item["id"] for item in chunks],
            documents=texts,
            embeddings=vectors,
            metadatas=[
                {
                    "source": item["source"],
                    "chunk_number": int(item["chunk_number"])
                }
                for item in chunks
            ]
        )

    return collection


# Small example relevance set for the supplied course-material files.
# Edit these query terms and source names for your own course materials.
EVALUATION_SET = [
    {
        "query": "What is retrieval augmented generation?",
        "relevant_sources": ["rag_basics.txt"]
    },
    {
        "query": "How does TF-IDF represent documents?",
        "relevant_sources": ["information_retrieval.txt"]
    },
    {
        "query": "What is multi-head attention?",
        "relevant_sources": ["transformers.txt"]
    }
]


def retrieve_from_chunks(query, chunks, k=3):
    """Simple exact vector retrieval used for evaluation."""
    texts = [item["text"] for item in chunks]
    if not texts:
        return []

    vectors = embedding_model.encode(texts, normalize_embeddings=True)
    query_vector = embedding_model.encode(
        [query], normalize_embeddings=True
    )[0]
    scores = np.dot(vectors, query_vector)
    indexes = np.argsort(scores)[::-1][:k]
    return [chunks[i] for i in indexes]


def calculate_hit_rate_and_mrr(chunks, k=3):
    """Calculate Hit Rate@K and Mean Reciprocal Rank."""
    hit_count = 0
    reciprocal_ranks = []

    for item in EVALUATION_SET:
        results = retrieve_from_chunks(item["query"], chunks, k)
        relevant = item["relevant_sources"]

        rank_found = 0
        for rank, result in enumerate(results, start=1):
            if result["source"] in relevant:
                rank_found = rank
                break

        if rank_found:
            hit_count += 1
            reciprocal_ranks.append(1 / rank_found)
        else:
            reciprocal_ranks.append(0)

    hit_rate = hit_count / len(EVALUATION_SET)
    mrr = sum(reciprocal_ranks) / len(EVALUATION_SET)
    return hit_rate, mrr


def make_context(results):
    """Build context and citation labels from retrieved chunks."""
    context_parts = []
    citations = []

    for number, item in enumerate(results, start=1):
        label = f"[{number}]"
        context_parts.append(f"{label} {item['text']}")
        citations.append({
            "citation": label,
            "source": item["source"],
            "chunk_number": item["chunk_number"]
        })

    return "\n\n".join(context_parts), citations


def generate_grounded_answer(question, context):
    """Ask a local Ollama model to answer using only the supplied context."""
    prompt = f"""
Answer the question using only the context below.
If the answer is not in the context, say:
"I could not find this information in the course material."
Do not add outside facts. Add citation labels such as [1] after claims.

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
        # Simple fallback: return retrieved text rather than inventing an answer.
        if not context:
            return "I could not find this information in the course material."
        return (
            "Local Ollama was not available. Here is the retrieved course "
            "material to help answer the question:\n" + context
        )


def rag_answer(question, k=3):
    """Retrieve context, generate an answer and return source citations."""
    chunks = prepare_chunks()
    results = retrieve_from_chunks(question, chunks, k=k)
    context, citations = make_context(results)

    if not results:
        return {
            "question": question,
            "answer": "No course material was found.",
            "citations": []
        }

    answer = generate_grounded_answer(question, context)
    return {
        "question": question,
        "answer": answer,
        "citations": citations
    }
