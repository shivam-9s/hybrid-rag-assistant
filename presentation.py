from html import escape
import re
from markdown_it import MarkdownIt


def format_answer(reply, pages):
    md = MarkdownIt("commonmark", {"html": False, "breaks": True})
    md.disable(["link", "image", "autolink"]).enable("table")

    def cite(match):
        page = int(match[1])
        if page not in pages:
            return match[0]
        return f'<span class="cite">p. {page}</span>'

    def render_text(tokens, idx, options, env):
        return re.sub(r"\[p\.\s*(\d{1,5})\]", cite, escape(tokens[idx].content))

    md.renderer.rules["text"] = render_text
    return md.render(reply)
