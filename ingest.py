"""Build an in-memory search index for a local PDF."""
from pathlib import Path

from retriever import Search, read_pdf


def create_vector_store(pdf_path):
    from fastembed import TextEmbedding
    search = Search(read_pdf(Path(pdf_path).read_bytes()))
    search.add_vectors(TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2"))
    return search


if __name__ == "__main__":
    import sys
    index = create_vector_store(sys.argv[1])
    print(f"Indexed {len(index.chunks)} passages")
