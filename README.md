<div align="center">

# Hybrid RAG Document Assistant

**Ask questions about a PDF, get page references, and check the original text.**

[![Open live application](https://img.shields.io/badge/Open_live_application-0E766E?style=for-the-badge&logo=streamlit&logoColor=white)](https://hybrid-rag-assistant-shivam.streamlit.app/)
[![GitHub repository](https://img.shields.io/badge/GitHub_repository-202940?style=for-the-badge&logo=github&logoColor=white)](https://github.com/shivam-9s/hybrid-rag-assistant)

[![Hybrid RAG homepage with a floating PDF and the headline Ask your PDF. Check the source.](docs/images/rag-home.jpg)](https://hybrid-rag-assistant-shivam.streamlit.app/)

[🌐 Live application](https://hybrid-rag-assistant-shivam.streamlit.app/) · [💻 GitHub repository](https://github.com/shivam-9s/hybrid-rag-assistant) · [Try the demo](#try-the-demo) · [Run locally](#run-locally)

</div>

## Try the demo

1. Open the [live application](https://hybrid-rag-assistant-shivam.streamlit.app/) and select **Try a sample PDF**. The app indexes a two-page campus garden proposal.
2. Paste the question below into the chat and press **Enter**.
3. Expand **View source passages**. Check the start date and tree count on page 1, then the budget on page 2.

> Summarize the pilot in three numbered points: start date, trees and budget.

![Live sample answer showing 12 August and 80 trees on page 1, and an INR 24,000 budget on page 2](docs/images/rag-summary.jpg)

## 📄 Work with your own PDF

| Step | What to do |
| --- | --- |
| 📥 Upload | Choose a searchable PDF and click **Process PDF**. Scanned images need OCR first. |
| 🔍 Ask | Use a suggested question or type your own. Include the subject in each question because the model answers each one independently. |
| 📌 Verify | Match the page badges to the excerpts under **View source passages**. Check important details against the PDF. |
| 💾 Save | Select **Export chat** to download questions, answers and excerpts as a text file before switching documents. |

**File limits** · 15 MB per PDF · 150 pages · 600 passages

The index and chat stay in session memory. Changing documents clears the conversation. For AI answers, Groq receives the question and up to four retrieved passages. Avoid uploading sensitive material. A summary can miss information outside those passages.

## 🧠 How hybrid search works

A question about *funding* might refer to a passage titled *Budget*. Semantic search looks for that connection, while keyword search helps locate exact terms such as a project code. Reciprocal rank fusion combines both rankings.

```mermaid
flowchart TD
    A[Searchable PDF] --> B[Extract text by page]
    B --> C[Create overlapping passages]
    C --> D[MiniLM + FAISS]
    C --> E[BM25+ keyword search]
    D --> F[Reciprocal rank fusion]
    E --> F
    F --> G[Top four passages or fewer]
    G --> H[Groq answer with page citations]
    G --> I[Original excerpts]
    H --> J[Streamlit chat]
    I --> J
```

If MiniLM is unavailable, keyword search still works. If Groq is unavailable, the app shows a matching sentence when possible and keeps the retrieved passages available for inspection.

## 🧰 Technology

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector_search-0E766E)
![BM25+](https://img.shields.io/badge/BM25%2B-Keyword_search-6454BA)
![Groq](https://img.shields.io/badge/Groq-Inference-E6522C)

| Component | Implementation |
| --- | --- |
| Interface and answer cards | [Streamlit](app.py), [Markdown rendering](presentation.py) and [CSS animations](style.css) |
| PDF extraction and retrieval | [pypdf, FastEmbed, MiniLM, FAISS and BM25+](retriever.py) |
| Answer generation | [Groq model selection and excerpt fallback](rag_chain.py) |
| Tests | [PDF validation, ranking, sample chat, citations and model selection](test_app.py) |

## Run locally

Use Git and Python 3.12. The first semantic search downloads MiniLM, so allow extra time on the first run.

### 1. Clone the repository

```sh
git clone https://github.com/shivam-9s/hybrid-rag-assistant.git
cd hybrid-rag-assistant
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```sh
python -m pip install -r requirements.txt
```

### 4. Enable AI answers

Get a key from the [Groq Console](https://console.groq.com/keys). Set `GROQ_API_KEY` in your environment or Streamlit Secrets. Skip this step to try excerpt search without a key.

| Setting | Purpose |
| --- | --- |
| `GROQ_API_KEY` | Enables generated answers. Keep the key out of Git. |
| `GROQ_MODEL` | Optional environment variable to choose a specific model. By default the app selects an available supported model. |

### 5. Launch the app

```sh
python -m streamlit run streamlit_app.py
```

Open [localhost:8501](http://localhost:8501) or the local URL printed in your terminal. Both [streamlit_app.py](streamlit_app.py) and [app.py](app.py) launch the same interface.

## 🧪 Run the tests

```sh
python -m pip install pytest
python -m pytest -q
```

The offline tests use a synthetic encoder and simulated model selection. To check live generation, run the sample question above and verify both page references.

---

<div align="center">

**Built by [Shivam Kumar](https://github.com/shivam-9s)**

[Launch the app](https://hybrid-rag-assistant-shivam.streamlit.app/) · [Browse the code](https://github.com/shivam-9s/hybrid-rag-assistant) · [Report an issue](https://github.com/shivam-9s/hybrid-rag-assistant/issues)

</div>
