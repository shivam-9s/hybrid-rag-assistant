from io import BytesIO
import re

from pypdf import PdfReader
from rank_bm25 import BM25Plus


def read_pdf(data):
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        raise ValueError("Please unlock this PDF before uploading it.")
    if len(reader.pages) > 150:
        raise ValueError("Choose a shorter PDF (up to 150 pages).")
    chunks = []
    for number, page in enumerate(reader.pages, 1):
        text = " ".join((page.extract_text() or "").split())
        while text:
            end = len(text) if len(text) <= 900 else max(760, text.rfind(" ", 0, 900))
            if tokens(text[:end]):
                chunks.append((number, text[:end]))
            if len(chunks) > 600:
                raise ValueError("Too much text. Try uploading a shorter section.")
            text = text[end-120:] if end < len(text) else ""
    if not chunks:
        raise ValueError("No readable text found. Try a searchable PDF or run OCR first.")
    return chunks


def tokens(text):
    return re.findall(r"\w+", text.casefold())


class Search:
    def __init__(self, chunks):
        self.chunks = chunks
        self.words = BM25Plus([tokens(t) for _, t in chunks], delta=0)
        self.index = None

    def add_vectors(self, model):
        import faiss
        import numpy as np

        vectors = np.asarray(list(model.embed([t for _, t in self.chunks])), dtype="float32")
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        self.model, self.index = model, index

    def find(self, query):
        scores = self.words.get_scores(tokens(query))
        rankings = [[i for i in scores.argsort()[::-1][:12] if scores[i] > 0]]
        if self.index is not None:
            import numpy as np

            vector = np.asarray(list(self.model.embed([query])), dtype="float32")
            _, ids = self.index.search(vector, min(12, len(self.chunks)))
            rankings.append(ids[0])
        # Reciprocal rank fusion keeps both rankings on the same scale.
        fused = {}
        for ranking in rankings:
            for rank, i in enumerate(ranking, 1):
                fused[i] = fused.get(i, 0) + 1 / (20 + rank)
        return [self.chunks[i] for i in sorted(fused, key=fused.get, reverse=True)[:4]]
