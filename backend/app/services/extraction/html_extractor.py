"""HTML extraction with BeautifulSoup. Renders the DOM to lightweight markdown
so headings, lists, tables, code blocks and math survive extraction. Scripts and
styles are always dropped; navigation/site chrome optionally."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, Comment, Declaration, Doctype, NavigableString, ProcessingInstruction, Tag

from app.core.exceptions import ExtractionError
from app.services.extraction.base import BaseExtractor, ExtractedUnit
from app.utils.text import render_markdown_table

SKIP_TAGS = {
    "script", "style", "noscript", "template", "svg", "canvas", "iframe", "object",
    "embed", "head", "button", "select", "option", "input", "textarea", "link", "meta",
}
BLOCK_TAGS = {
    "p", "div", "section", "article", "main", "header", "footer", "aside", "nav", "figure",
    "figcaption", "address", "details", "summary", "dl", "dt", "dd", "form", "fieldset",
    "body", "html", "center", "caption",
}
BOILERPLATE_ROLES = re.compile(r"^(navigation|banner|contentinfo|complementary|search)$", re.I)
_WS = re.compile(r"\s+")
_LANG_CLASS = re.compile(r"^(?:language|lang)-([\w+#.-]+)$")


class HtmlExtractor(BaseExtractor):
    name = "beautifulsoup"
    version = "1.0.0"
    formats = ("html",)

    def extract(self, path: Path) -> Iterator[ExtractedUnit]:
        raw = path.read_bytes()
        try:
            soup = BeautifulSoup(raw, "lxml")
        except Exception as exc:
            raise ExtractionError(f"Could not parse HTML ({exc}).") from exc
        del raw

        meta: dict[str, Any] = {}
        if soup.title and soup.title.string:
            meta["title"] = soup.title.string.strip()
        html_tag = soup.find("html")
        if isinstance(html_tag, Tag) and html_tag.get("lang"):
            meta["declared_language"] = str(html_tag.get("lang"))
        description = soup.find("meta", attrs={"name": "description"})
        if isinstance(description, Tag) and description.get("content"):
            meta["description"] = str(description.get("content")).strip()
        canonical = soup.find("link", rel="canonical")
        if isinstance(canonical, Tag) and canonical.get("href"):
            meta["canonical_url"] = str(canonical.get("href"))

        _convert_math_scripts(soup)
        root: Tag = soup
        if self.options.html_remove_boilerplate:
            removed = _remove_boilerplate(soup)
            meta["boilerplate_elements_removed"] = removed
            main = soup.find("main")
            articles = soup.find_all("article")
            if isinstance(main, Tag):
                root = main
            elif len(articles) == 1 and isinstance(articles[0], Tag):
                root = articles[0]
            elif isinstance(soup.body, Tag):
                root = soup.body
        elif isinstance(soup.body, Tag):
            root = soup.body

        headings = [
            {"level": int(h.name[1]), "text": _WS.sub(" ", h.get_text(" ", strip=True))}
            for h in root.find_all(["h1", "h2", "h3", "h4", "h5", "h6"])
        ][:500]
        if headings:
            meta["headings"] = headings

        content = MarkdownRenderer().render(root)
        title = meta.get("title") or next((h["text"] for h in headings if h["level"] == 1), None)
        yield ExtractedUnit(content=content, metadata=meta, title=title)


def _convert_math_scripts(soup: BeautifulSoup) -> None:
    """MathJax-style <script type="math/tex"> carries TeX; keep it as $...$."""
    for script in soup.find_all("script", attrs={"type": re.compile(r"math/tex", re.I)}):
        tex = script.string or ""
        display = "mode=display" in str(script.get("type", ""))
        script.replace_with(NavigableString(f"$${tex}$$" if display else f"${tex}$"))


def _remove_boilerplate(soup: BeautifulSoup) -> int:
    removed = 0
    candidates: list[Tag] = list(soup.find_all(["nav", "aside"]))
    candidates += [t for t in soup.find_all(attrs={"role": BOILERPLATE_ROLES}) if isinstance(t, Tag)]
    candidates += [
        t for t in soup.find_all(["header", "footer"])
        if isinstance(t, Tag) and t.find_parent(["article", "main"]) is None
    ]
    for tag in candidates:
        if getattr(tag, "decomposed", False):
            continue
        tag.decompose()
        removed += 1
    return removed


class MarkdownRenderer:
    def __init__(self) -> None:
        self._code_blocks: list[str] = []

    def render(self, node: Tag) -> str:
        text = _postprocess(self._children(node))
        for index, block in enumerate(self._code_blocks):
            text = text.replace(f"\x00CODE{index}\x00", block)
        return text.strip()

    def _children(self, node: Tag) -> str:
        return "".join(self._node(child) for child in node.children)

    def _node(self, node: Any) -> str:
        if isinstance(node, (Comment, Doctype, Declaration, ProcessingInstruction)):
            return ""
        if isinstance(node, NavigableString):
            return _WS.sub(" ", str(node))
        if not isinstance(node, Tag) or not node.name:
            return ""
        name = node.name.lower()
        if name in SKIP_TAGS:
            return ""
        if len(name) == 2 and name[0] == "h" and name[1] in "123456":
            text = _WS.sub(" ", node.get_text(" ", strip=True))
            return f"\n\n{'#' * int(name[1])} {text}\n\n" if text else ""
        if name == "br":
            return "\n"
        if name == "hr":
            return "\n\n---\n\n"
        if name == "pre":
            return self._pre(node)
        if name == "code":
            code = node.get_text()
            if not code.strip():
                return ""
            fence = "``" if "`" in code else "`"
            return f"{fence}{code}{fence}"
        if name in ("ul", "ol"):
            return "\n\n" + self._list(node, 0) + "\n\n"
        if name == "table":
            return "\n\n" + self._table(node) + "\n\n"
        if name == "blockquote":
            inner = _postprocess(self._children(node)).strip()
            quoted = "\n".join(f"> {line}" if line else ">" for line in inner.split("\n"))
            return f"\n\n{quoted}\n\n"
        if name == "math":
            return self._math(node)
        if name == "img":
            return ""
        if name in BLOCK_TAGS or name == "li":
            return "\n\n" + self._children(node) + "\n\n"
        if name in ("td", "th"):
            return self._children(node) + " "
        return self._children(node)

    def _pre(self, node: Tag) -> str:
        code = node.get_text().replace("\r\n", "\n").replace("\r", "\n")
        classes = list(node.get("class") or [])
        inner_code = node.find("code")
        if isinstance(inner_code, Tag):
            classes += list(inner_code.get("class") or [])
        lang = ""
        for cls in classes:
            if match := _LANG_CLASS.match(str(cls)):
                lang = match.group(1)
                break
        fence = "````" if "```" in code else "```"
        self._code_blocks.append(f"{fence}{lang}\n{code.strip(chr(10))}\n{fence}")
        return f"\n\n\x00CODE{len(self._code_blocks) - 1}\x00\n\n"

    def _list(self, node: Tag, depth: int) -> str:
        ordered = node.name == "ol"
        try:
            index = int(node.get("start", 1))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            index = 1
        items = node.find_all("li", recursive=False)
        if not items:
            return _postprocess(self._children(node)).strip()
        lines: list[str] = []
        indent = "  " * depth
        for item in items:
            nested: list[str] = []
            parts: list[str] = []
            for child in item.children:
                if isinstance(child, Tag) and child.name in ("ul", "ol"):
                    nested.append(self._list(child, depth + 1))
                else:
                    parts.append(self._node(child))
            text = _postprocess("".join(parts)).strip().replace("\n", "\n" + indent + "  ")
            marker = f"{index}." if ordered else "-"
            lines.append(f"{indent}{marker} {text}")
            lines.extend(nested)
            index += 1
        return "\n".join(lines)

    def _table(self, node: Tag) -> str:
        rows: list[list[str]] = []
        for tr in node.find_all("tr"):
            if tr.find_parent("table") is not node:
                continue  # nested table rows are rendered as cell text
            cells: list[str] = []
            for cell in tr.find_all(["th", "td"], recursive=False):
                text = _WS.sub(" ", cell.get_text(" ", strip=True))
                cells.append(text)
                try:
                    span = int(cell.get("colspan", 1))  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    span = 1
                cells.extend([""] * (min(span, 50) - 1))
            if any(cells):
                rows.append(cells)
        caption = node.find("caption")
        caption_text = _WS.sub(" ", caption.get_text(" ", strip=True)) if isinstance(caption, Tag) else ""
        if not rows:
            return caption_text
        if len(rows) == 1 or max(len(r) for r in rows) == 1:
            body = "\n".join(" ".join(r) for r in rows)  # layout table, not data
        else:
            body = render_markdown_table(rows[0], rows[1:])
        return f"{caption_text}\n\n{body}" if caption_text else body

    @staticmethod
    def _math(node: Tag) -> str:
        annotation = node.find("annotation", attrs={"encoding": "application/x-tex"})
        tex = annotation.get_text() if isinstance(annotation, Tag) else node.get("alttext")
        if tex:
            return f"$${tex}$$" if node.get("display") == "block" else f"${tex}$"
        return node.get_text(" ")


def _postprocess(text: str) -> str:
    text = text.replace("\r", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"(^|\n) (?=\S)", r"\1", text)
    text = re.sub(r"(?<=\S)[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text
