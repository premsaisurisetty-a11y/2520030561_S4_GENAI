from common import *


# Relevance dataset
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
    """Retrieve the most relevant document chunks using embeddings."""

    texts = [item["text"] for item in chunks]

    if not texts:
        return []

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


def calculate_hit_rate_and_mrr(chunks, k=3):
    """Calculate Hit Rate@K and Mean Reciprocal Rank."""

    hit_count = 0
    reciprocal_ranks = []

    for item in EVALUATION_SET:

        results = retrieve_from_chunks(
            item["query"],
            chunks,
            k
        )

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


def experiment_4_evaluate():
    """Compare chunk sizes and retrieval-k values."""

    print("\n========== EXPERIMENT 4 ==========")

    print("\nChunk size and retrieval-k measurement")
    print("Chunk sizes: 80, 120, 180 words")
    print("K values: 1, 3, 5")

    for chunk_size in [80, 120, 180]:

        chunks = prepare_chunks(
            chunk_size=chunk_size,
            overlap=20
        )

        if not chunks:
            print("No course documents found in data folder.")
            return

        print(f"\nChunk size = {chunk_size}")

        for k in [1, 3, 5]:

            hit_rate, mrr = calculate_hit_rate_and_mrr(
                chunks,
                k=min(k, len(chunks))
            )

            print(
                f"k={k} | "
                f"Hit Rate@k={hit_rate:.3f} | "
                f"MRR={mrr:.3f}"
            )

    print("\nExperiment 4 completed successfully!")

    print("Choose the chunk size and k that give good Hit Rate and MRR.")


if __name__ == "__main__":
    experiment_4_evaluate()