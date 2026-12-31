# Hybrid RAG Document Assistant

[Open the Streamlit app](https://hybrid-rag-assistant-shivam.streamlit.app) · [Shivam Kumar](https://github.com/shivam-9s)

Ask questions about a searchable PDF and check the retrieved passages by page. Choose **Try a sample PDF** and ask about the approved budget. Page 2 of the campus garden proposal lists INR 24,000.

## How it works

| Stage | Implementation |
| --- | --- |
| Read | pypdf extracts text into overlapping passages within each page. Scans need OCR first. |
| Retrieve | FastEmbed runs MiniLM with ONNX. FAISS ranks normalized vectors and BM25+ scores keyword matches. |
| Combine | Reciprocal rank fusion selects up to four passages. Keyword search still works if the encoder is unavailable. |
| Answer | Groq receives the question and selected excerpts. Check generated citations against the expandable source text. If generation fails, excerpts remain available. |

The app keeps each index and chat in session memory. Switching documents clears the chat. Export a text copy before switching. Each question is answered independently. Avoid uploading sensitive documents.

## Run locally

Use Python 3.12 in a virtual environment. Set GROQ_API_KEY in the environment or Streamlit Secrets for generated answers. GROQ_MODEL optionally pins a model instead of selecting an available chat model from Groq. Keep credentials out of Git.

~~~sh
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
~~~

Both app.py and streamlit_app.py launch the same workspace. The first semantic search setup downloads MiniLM. Upload limits are 15 MB, 150 pages and 600 passages. For document-wide summaries, remember that only the retrieved passages reach the model.

## Tests

Run `python -m pip install pytest` and `python -m pytest -q`. Offline tests use a synthetic encoder and exercise the no-key fallback without sending documents to Groq.
