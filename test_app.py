from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from retriever import Search, read_pdf
import pytest


class Encoder:
    def embed(self, texts):
        return iter([[1., 0.] if t != "ORCHID" else [0., 1.] for t in texts])


def test_fusion():
    search = Search(list(enumerate(["a", "b", "c", "d", "ORCHID"], 1)))
    search.add_vectors(Encoder())
    assert (5, "ORCHID") in search.find("orchid?")
    assert len(search.find("orchid?")) == 4


def test_invalid():
    from pypdf.errors import PdfReadError
    with pytest.raises(PdfReadError):
        read_pdf(b"bad")


def test_blank():
    from pypdf import PdfWriter
    from io import BytesIO
    buf = BytesIO()
    pdf = PdfWriter()
    pdf.add_blank_page(100, 100)
    pdf.write(buf)
    with pytest.raises(ValueError, match="No readable"):
        read_pdf(buf.getvalue())


@patch("fastembed.TextEmbedding", return_value=Encoder())
@patch.dict("os.environ", GROQ_API_KEY="")
@pytest.mark.parametrize("entry", ["app.py", "streamlit_app.py"])
def test_sample(_, entry):
    app = AppTest.from_file(entry).run()
    app.button[0].click().run()
    app.button[1].click().run()
    assert not app.exception
    assert app.session_state.history[0][2][0][0] == 2
    app.chat_input[0].set_value("pilot").run()
    assert len(app.session_state.history) == 2
    app.button[1].click().run()
    assert not app.session_state.history


def test_quote():
    from rag_chain import answer
    reply = answer("What is the budget?", [(2, "Other text. Budget is INR 24,000.")], None)
    assert reply.startswith("“Budget is INR 24,000.” [p. 2]")


def test_model_selection(monkeypatch):
    from unittest.mock import Mock
    from rag_chain import complete
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    client = Mock()
    client.models.list.return_value.data = [Mock(id="openai/gpt-oss-20b")]
    complete(client, [])
    assert client.chat.completions.create.call_args.kwargs["model"] == "openai/gpt-oss-20b"


def test_format():
    from presentation import format_answer
    result = format_answer("**Main points**\n\n1. **Cost** [p. 2]\n2. Time [p. 6]\n\n<script> ![x](https://example.org)", {2})
    assert "<strong>Cost</strong>" in result and "<ol>" in result
    assert result.count('class="cite"') == 1 and "[p. 6]" in result
    assert "<script>" not in result and "<img" not in result
