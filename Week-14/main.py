from common import *


def create_chroma_collection(chunks, collection_name="course_material"):
    """Create a Chroma collection and store document embeddings."""

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Remove old collection if it exists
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
            texts,
            normalize_embeddings=True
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


def experiment_3_hnsw():
    """Compare Chroma HNSW with exact cosine similarity."""

    chunks = prepare_chunks()

    if len(chunks) < 2:
        print("Add more course material before running this experiment.")
        return

    print(f"Loaded {len(chunks)} document chunks.")

    collection = create_chroma_collection(chunks)

    query = input("\nEnter a query for HNSW testing: ").strip()

    if not query:
        print("Please enter a query.")
        return

    # Generate embeddings
    vectors = embedding_model.encode(
        [item["text"] for item in chunks],
        normalize_embeddings=True
    )

    query_vector = embedding_model.encode(
        [query],
        normalize_embeddings=True
    )[0]

    k = min(3, len(chunks))

    # EXACT COSINE SIMILARITY SEARCH
    start = time.perf_counter()

    exact_scores = np.dot(vectors, query_vector)

    exact_ids = [
        chunks[i]["id"]
        for i in np.argsort(exact_scores)[::-1][:k]
    ]

    exact_time = (time.perf_counter() - start) * 1000

    # CHROMA HNSW SEARCH
    start = time.perf_counter()

    result = collection.query(
        query_embeddings=[query_vector.tolist()],
        n_results=k
    )

    chroma_time = (time.perf_counter() - start) * 1000

    approximate_ids = result["ids"][0]

    # CALCULATE RECALL
    recall = len(
        set(exact_ids) & set(approximate_ids)
    ) / k

    print("\n========== EXPERIMENT 3 RESULTS ==========")

    print(f"\nExact Search Time: {exact_time:.3f} ms")
    print(f"Chroma HNSW Search Time: {chroma_time:.3f} ms")
    print(f"Recall@{k}: {recall:.3f}")

    print("\nExact Search Results:")
    for doc_id in exact_ids:
        print(doc_id)

    print("\nHNSW Search Results:")
    for doc_id in approximate_ids:
        print(doc_id)

    print("\nExperiment 3 completed successfully!")


if __name__ == "__main__":
    experiment_3_hnsw()