"""Automated validation for Web tutorial rendering, all 54 tutorials, and EN/ZH READMEs."""

from html import escape
import json
from pathlib import Path
import re
import tempfile
from threading import Thread
import unittest
from urllib.request import ProxyHandler, build_opener

from markdown_it import MarkdownIt
import torch

from tests import REPO_ROOT, create_tiny_qwen3_checkpoint
from llm_inference_workshop.config import EngineConfig
from llm_inference_workshop.engine.attention import AttentionBackend
from llm_inference_workshop.web.__main__ import WebServer, tutorial_html
from llm_inference_workshop.web.inference import InferenceService


REQUIRED_HEADINGS = (
    "## Overview",
    "## How It Works",
    "## Implementation in This Codebase",
    "## Try It in the Workshop",
    "## Constraints and Trade-offs",
)

HTML_CHECK_MD = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"])
MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
BACKTICK_PATH_RE = re.compile(r"`((?:llm_inference_workshop|configs)/[^`\s]+)`")
HTML_TAG_NAME_RE = re.compile(r"</?([a-zA-Z][a-zA-Z0-9-]*)\b")
STANDARD_HTML_TAGS = {
    "a", "b", "blockquote", "br", "code", "details", "div", "em", "h1", "h2", "h3", "h4",
    "hr", "i", "img", "li", "ol", "p", "pre", "s", "script", "span", "strong", "sub",
    "summary", "sup", "table", "tbody", "td", "th", "thead", "tr", "ul",
}


def _extract_app_js_tutorial_paths() -> set[str]:
    app_js = (REPO_ROOT / "llm_inference_workshop/web/static/app.js").read_text(encoding="utf-8")
    tutorials_block = re.search(r"const tutorials = (\{.*?\n\});", app_js, re.S)
    phase_block = re.search(r"const phaseTutorials = (\{.*?\n\});", app_js, re.S)
    if not tutorials_block or not phase_block:
        raise AssertionError("Failed to locate tutorials or phaseTutorials in app.js")

    paths: set[str] = set()
    for folder, entries in re.findall(r'\["([a-z0-9-]+)",\s*\{([^}]+)\}\]', tutorials_block.group(1)):
        for slug in re.findall(r':\s*"([a-z0-9-]+)"', entries):
            paths.add(f"tutorials/{folder}/{slug}.md")

    for phase_name, body in re.findall(r"(\w+):\s*\{([^}]+)\}", phase_block.group(1)):
        for slug in re.findall(r'"([a-z0-9-]+)"\s*:', body):
            paths.add(f"tutorials/{phase_name}/{slug}.md")
    return paths


def _extract_pyproject_tutorial_dirs() -> set[str]:
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    section = text.split("[tool.setuptools.data-files]", 1)[1]
    return set(re.findall(r'"(tutorials/[a-z0-9-]+/\*\.md)"', section))


def _strip_fenced_code(text: str) -> str:
    return re.sub(r"```.*?```", "", text, flags=re.S)


def _find_raw_html_tokens(text: str) -> list[str]:
    hits: list[str] = []
    for token in HTML_CHECK_MD.parse(text):
        if token.type == "html_block":
            match = HTML_TAG_NAME_RE.match(token.content.strip())
            if match and match.group(1).lower() in STANDARD_HTML_TAGS:
                hits.append(token.content.strip())
        elif token.children:
            for child in token.children:
                if child.type == "html_inline":
                    match = HTML_TAG_NAME_RE.match(child.content.strip())
                    if match and match.group(1).lower() in STANDARD_HTML_TAGS:
                        hits.append(child.content.strip())
    return hits


class TutorialsAndDocsTest(unittest.TestCase):
    def test_tutorial_html_renderer_tables_strikethrough_and_escaping(self):
        source = (
            "# Sample Tutorial\n\n"
            "| Column A | Column B |\n"
            "| --- | ---: |\n"
            "| alpha | 42 |\n\n"
            "~~deprecated~~\n\n"
            "```python\nx = 1\n```\n\n"
            "<script>alert(1)</script>\n"
        )
        rendered = tutorial_html(source).decode("utf-8")
        self.assertIn("<title>Sample Tutorial | LLM Inference Workshop</title>", rendered)
        self.assertIn("<h1>Sample Tutorial</h1>", rendered)
        self.assertIn("<table>", rendered)
        self.assertIn("<thead>", rendered)
        self.assertIn("<td>alpha</td>", rendered)
        self.assertIn("<s>deprecated</s>", rendered)
        self.assertIn("<pre><code class=\"language-python\">x = 1\n</code></pre>", rendered)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", rendered)
        self.assertNotIn("<script>alert(1)</script>", rendered)

    def test_tutorials_bijection_with_app_js_and_pyproject(self):
        disk_paths = {
            path.relative_to(REPO_ROOT).as_posix()
            for path in (REPO_ROOT / "tutorials").glob("*/*.md")
        }
        self.assertEqual(len(disk_paths), 54)
        js_paths = _extract_app_js_tutorial_paths()
        self.assertEqual(disk_paths, js_paths)

        disk_globs = {f"tutorials/{path.parent.name}/*.md" for path in (REPO_ROOT / "tutorials").glob("*/*.md")}
        pyproject_globs = _extract_pyproject_tutorial_dirs()
        self.assertEqual(disk_globs, pyproject_globs)

    def test_all_54_tutorials_structure_and_links(self):
        tutorial_files = sorted((REPO_ROOT / "tutorials").glob("*/*.md"))
        self.assertEqual(len(tutorial_files), 54)
        for path in tutorial_files:
            rel = path.relative_to(REPO_ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            lines = text.splitlines()
            self.assertGreater(len(lines), 0, msg=rel)
            self.assertTrue(lines[0].startswith("# "), msg=f"{rel}: line 1 must be an H1")
            non_empty = [line for line in lines if line.strip()]
            self.assertGreaterEqual(len(non_empty), 40, msg=f"{rel}: too few non-empty lines ({len(non_empty)})")

            positions = []
            for heading in REQUIRED_HEADINGS:
                self.assertIn(heading, lines, msg=f"{rel}: missing heading {heading!r}")
                positions.append(lines.index(heading))
            self.assertEqual(positions, sorted(positions), msg=f"{rel}: headings out of order")

            self.assertNotRegex(text.lower(), r"\bunillm\b|uni-llm", msg=f"{rel}: stale package/brand name")
            raw_html = _find_raw_html_tokens(text)
            self.assertEqual(raw_html, [], msg=f"{rel}: raw HTML found: {raw_html}")

            prose = _strip_fenced_code(text)
            for match in MARKDOWN_LINK_RE.finditer(prose):
                target = match.group(1).strip()
                if target.startswith(("http://", "https://", "#")):
                    continue
                target_file = target.split("#", 1)[0]
                self.assertFalse(
                    target_file.startswith("docs/") or "/docs/" in target_file,
                    msg=f"{rel}: link to gitignored docs/: {target}",
                )
                resolved = (path.parent / target_file).resolve()
                self.assertTrue(resolved.exists(), msg=f"{rel}: broken relative link {target}")

            for match in BACKTICK_PATH_RE.finditer(text):
                ref = match.group(1).split("#", 1)[0].split(":", 1)[0].rstrip(".,)")
                self.assertTrue((REPO_ROOT / ref).exists(), msg=f"{rel}: broken code path `{ref}`")

    def test_readmes_cross_links_and_relative_paths(self):
        en_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        zh_text = (REPO_ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
        self.assertIn("(README.zh-CN.md)", en_text)
        self.assertIn("(README.md)", zh_text)

        for name, text in (("README.md", en_text), ("README.zh-CN.md", zh_text)):
            self.assertNotRegex(text.lower(), r"\bunillm\b|uni-llm", msg=f"{name}: stale package/brand name")
            prose = _strip_fenced_code(text)
            for match in MARKDOWN_LINK_RE.finditer(prose):
                target = match.group(1).strip()
                if target.startswith(("http://", "https://", "#")):
                    continue
                target_file = target.split("#", 1)[0]
                self.assertFalse(
                    target_file == "docs" or target_file.startswith("docs/"),
                    msg=f"{name}: link to gitignored docs/: {target}",
                )
                resolved = (REPO_ROOT / target_file).resolve()
                self.assertTrue(resolved.exists(), msg=f"{name}: broken relative link {target}")

    def test_live_http_serves_all_54_tutorials_and_styles(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = create_tiny_qwen3_checkpoint(Path(tmp) / "qwen3_docs", torch_dtype="float32", seed=3)
            engine = EngineConfig(model_id=str(checkpoint), device="cpu", attention=AttentionBackend.SDPA)
            service = InferenceService(engine, torch.device("cpu"), default_max_new_tokens=4)
            server = WebServer(0, service)
            http_thread = Thread(target=server.serve_forever, daemon=True)
            http_thread.start()
            opener = build_opener(ProxyHandler({}))
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                with opener.open(f"{base}/", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("LLM Inference Workshop", resp.read().decode("utf-8"))
                with opener.open(f"{base}/styles.css", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    css = resp.read().decode("utf-8")
                    self.assertIn(".tutorial-article table", css)
                    self.assertIn(".tutorial-article pre", css)

                tutorial_files = sorted((REPO_ROOT / "tutorials").glob("*/*.md"))
                self.assertEqual(len(tutorial_files), 54)
                for path in tutorial_files:
                    rel = path.relative_to(REPO_ROOT).as_posix()
                    h1 = path.read_text(encoding="utf-8").splitlines()[0].removeprefix("# ").strip()
                    with opener.open(f"{base}/{rel}", timeout=5) as resp:
                        self.assertEqual(resp.status, 200, msg=rel)
                        body = resp.read().decode("utf-8")
                        self.assertIn('<article class="panel tutorial-article">', body, msg=rel)
                        self.assertIn(f"<h1>{escape(h1)}</h1>", body, msg=rel)
            finally:
                server.shutdown()
                server.server_close()
                http_thread.join(timeout=5)
                service.close()


if __name__ == "__main__":
    unittest.main()
