from common import prepare_chunks, save_chunks_to_mongodb


def experiment_2_ingestion():
    """Run the ingestion pipeline and save chunks in MongoDB."""

    chunks = prepare_chunks(chunk_size=120, overlap=30)

    if not chunks:
        print("No course documents found. Add .txt files inside data/.")
        return

    print(f"Created {len(chunks)} chunks.")

    save_chunks_to_mongodb(chunks)


if __name__ == "__main__":
    experiment_2_ingestion()