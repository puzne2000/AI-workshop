"""Interactive arXiv paper search and downloader using LangChain + Gemini.

Usage:
    python arxiv_chatgpt_search.py

    The program asks for a research prompt, searches arXiv, summarizes the
    results with Gemini, and opens an interactive picker. Use the arrow keys
    to move between papers, Enter to select papers, and d to download selected
    PDFs.

Headless usage:
    python arxiv_chatgpt_search.py --prompt "diffusion models for medical imaging" --download none
    python arxiv_chatgpt_search.py --prompt "graph neural networks" --max-results 10 --download all

Configuration:
    Put credentials and defaults in a local .env file:

    GOOGLE_API_KEY=your-api-key
    GEMINI_MODEL=gemini-2.5-flash

Output:
    Selected PDFs are saved to PDFs/YYYY-MM-DD_HH-MM-SS/. The same folder also
    gets search_prompt.md with the searched prompt, generated arXiv query, and
    selected paper metadata.
"""

from __future__ import annotations

import argparse
import curses
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.documents import Document


ENV_FILE = Path(".env")


@dataclass
class ArxivSearchResult:
    topic: str
    query: str
    docs: list["Document"]
    summary: str


def load_local_env(path: Path = ENV_FILE) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def require_google_key() -> None:
    if not os.environ.get("GOOGLE_API_KEY"):
        raise SystemExit(
            "Missing GOOGLE_API_KEY. Set it first, for example:\n"
            'export GOOGLE_API_KEY="your-api-key"'
        )


def format_metadata(metadata: dict) -> str:
    fields = [
        ("Title", metadata.get("Title")),
        ("Authors", metadata.get("Authors")),
        ("Published", metadata.get("Published")),
        ("Entry ID", metadata.get("Entry ID")),
    ]
    return "\n".join(f"{label}: {value}" for label, value in fields if value)


def format_docs(docs: Iterable["Document"]) -> str:
    formatted = []
    for index, doc in enumerate(docs, start=1):
        excerpt = doc.page_content.strip().replace("\n", " ")
        if len(excerpt) > 1200:
            excerpt = f"{excerpt[:1200]}..."
        formatted.append(
            f"Paper {index}\n{format_metadata(doc.metadata)}\nAbstract/excerpt: {excerpt}"
        )
    return "\n\n".join(formatted)


def metadata_value(doc: "Document", key: str, default: str = "Unknown") -> str:
    value = doc.metadata.get(key)
    if value is None or value == "":
        return default
    return str(value)


def paper_title(doc: "Document") -> str:
    return metadata_value(doc, "Title", "Untitled paper")


def paper_authors(doc: "Document") -> str:
    return metadata_value(doc, "Authors", "Unknown authors")


def paper_entry_id(doc: "Document") -> str:
    return metadata_value(doc, "Entry ID", "")


def paper_pdf_url(doc: "Document") -> str:
    entry_id = paper_entry_id(doc)
    if not entry_id:
        return ""

    if "/abs/" in entry_id:
        return entry_id.replace("/abs/", "/pdf/") + ".pdf"
    if entry_id.startswith("http://arxiv.org/") or entry_id.startswith(
        "https://arxiv.org/"
    ):
        return entry_id.rstrip("/") + ".pdf"
    return f"https://arxiv.org/pdf/{entry_id}.pdf"


def safe_filename(value: str, max_length: int = 120) -> str:
    cleaned = re.sub(r"[^\w\s.-]", "", value, flags=re.ASCII)
    cleaned = re.sub(r"\s+", "_", cleaned.strip())
    if not cleaned:
        cleaned = "paper"
    return cleaned[:max_length].strip("._")


def build_llm(model: str, temperature: float) -> Any:
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=model, temperature=temperature)


def search_arxiv(topic: str, max_results: int, model: str) -> ArxivSearchResult:
    from langchain_community.retrievers import ArxivRetriever
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    load_local_env()
    require_google_key()

    query_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You write concise arXiv search queries. Return only the query text.",
            ),
            (
                "human",
                "Create an arXiv search query for this research topic:\n\n{topic}",
            ),
        ]
    )
    summary_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a research assistant. Summarize arXiv search results clearly "
                "and point out why each paper may be relevant.",
            ),
            (
                "human",
                "User topic:\n{topic}\n\n"
                "arXiv search query:\n{query}\n\n"
                "Papers:\n{papers}\n\n"
                "Return a short ranked list. For each paper include title, authors, "
                "year/date if available, arXiv link if available, and a relevance note.",
            ),
        ]
    )

    llm = build_llm(model=model, temperature=0)
    query_chain = query_prompt | llm | StrOutputParser()
    query = query_chain.invoke({"topic": topic}).strip()

    retriever = ArxivRetriever(
        load_max_docs=max_results,
        load_all_available_meta=True,
        get_full_documents=False,
    )
    docs = retriever.invoke(query)

    if not docs:
        return ArxivSearchResult(
            topic=topic,
            query=query,
            docs=[],
            summary=f"No arXiv papers found for query: {query}",
        )

    summary_chain = summary_prompt | llm | StrOutputParser()
    summary = summary_chain.invoke(
        {
            "topic": topic,
            "query": query,
            "papers": format_docs(docs),
        }
    )
    return ArxivSearchResult(topic=topic, query=query, docs=docs, summary=summary)


def choose_papers_interactive(docs: list["Document"]) -> set[int]:
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        return choose_papers_by_number(docs)

    def run(stdscr: curses.window) -> set[int]:
        curses.curs_set(0)
        current = 0
        selected: set[int] = set()

        while True:
            stdscr.erase()
            height, width = stdscr.getmaxyx()
            header = "Up/down: move | Enter: select | d: download selected | q: quit"
            stdscr.addnstr(0, 0, header, width - 1, curses.A_BOLD)

            visible_height = max(1, height - 3)
            start = max(0, min(current - visible_height + 1, len(docs) - visible_height))
            end = min(len(docs), start + visible_height)

            for row, index in enumerate(range(start, end), start=2):
                doc = docs[index]
                marker = "[x]" if index in selected else "[ ]"
                prefix = ">" if index == current else " "
                title = paper_title(doc)
                authors = paper_authors(doc)
                line = f"{prefix} {marker} {index + 1}. {title} | {authors}"
                attr = curses.A_REVERSE if index == current else curses.A_NORMAL
                stdscr.addnstr(row, 0, line, width - 1, attr)

            footer = f"Selected: {len(selected)}"
            stdscr.addnstr(height - 1, 0, footer, width - 1)
            stdscr.refresh()

            key = stdscr.getch()
            if key == curses.KEY_UP:
                current = max(0, current - 1)
            elif key == curses.KEY_DOWN:
                current = min(len(docs) - 1, current + 1)
            elif key in (curses.KEY_ENTER, 10, 13):
                if current in selected:
                    selected.remove(current)
                else:
                    selected.add(current)
            elif key in (ord("d"), ord("D")):
                return selected
            elif key in (ord("q"), ord("Q"), 27):
                return set()

    try:
        return curses.wrapper(run)
    except curses.error:
        return choose_papers_by_number(docs)


def choose_papers_by_number(docs: list["Document"]) -> set[int]:
    print("\nSelect papers to download by number, separated by commas.")
    print("Leave empty to skip downloading.\n")
    for index, doc in enumerate(docs, start=1):
        print(f"{index}. {paper_title(doc)}")
        print(f"   {paper_authors(doc)}")

    try:
        raw = input("\nPapers to download: ").strip()
    except EOFError:
        return set()
    if not raw:
        return set()

    selected: set[int] = set()
    for part in raw.split(","):
        try:
            number = int(part.strip())
        except ValueError:
            continue
        if 1 <= number <= len(docs):
            selected.add(number - 1)
    return selected


def write_search_markdown(
    output_dir: Path, result: ArxivSearchResult, selected_docs: list["Document"]
) -> None:
    lines = [
        "# arXiv Search",
        "",
        f"Search time: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Prompt",
        "",
        result.topic,
        "",
        "## arXiv Query",
        "",
        result.query,
        "",
        "## Selected Papers",
        "",
    ]

    for index, doc in enumerate(selected_docs, start=1):
        lines.extend(
            [
                f"### {index}. {paper_title(doc)}",
                "",
                f"- Authors: {paper_authors(doc)}",
                f"- Published: {metadata_value(doc, 'Published')}",
                f"- arXiv: {paper_entry_id(doc) or 'Unknown'}",
                f"- PDF: {paper_pdf_url(doc) or 'Unknown'}",
                "",
            ]
        )

    (output_dir / "search_prompt.md").write_text("\n".join(lines), encoding="utf-8")


def download_pdf(doc: "Document", output_dir: Path, index: int) -> Path:
    pdf_url = paper_pdf_url(doc)
    if not pdf_url:
        raise ValueError(f"No PDF URL found for {paper_title(doc)}")

    filename = f"{index:02d}_{safe_filename(paper_title(doc))}.pdf"
    output_path = output_dir / filename

    request = urllib.request.Request(
        pdf_url,
        headers={"User-Agent": "arxiv-gemini-search/1.0"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        output_path.write_bytes(response.read())
    return output_path


def download_selected_papers(result: ArxivSearchResult, selected: set[int]) -> Path | None:
    if not selected:
        print("\nNo papers selected for download.")
        return None

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = Path("PDFs") / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    selected_docs = [result.docs[index] for index in sorted(selected)]
    write_search_markdown(output_dir, result, selected_docs)

    print(f"\nDownloading {len(selected_docs)} paper(s) to {output_dir}...\n")
    for download_index, doc in enumerate(selected_docs, start=1):
        try:
            output_path = download_pdf(doc, output_dir, download_index)
            print(f"Downloaded: {output_path.name}")
        except (urllib.error.URLError, TimeoutError, ValueError) as error:
            print(f"Failed: {paper_title(doc)} ({error})")

    return output_dir


def parse_args() -> argparse.Namespace:
    load_local_env()
    parser = argparse.ArgumentParser(
        description=(
            "Search arXiv papers using LangChain and Gemini. By default the "
            "program asks for the research prompt interactively."
        ),
        epilog=(
            'Headless example: python arxiv_chatgpt_search.py --prompt '
            '"diffusion models for medical imaging" --max-results 5'
        ),
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=5,
        help="Maximum number of arXiv papers to retrieve.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
        help="Gemini chat model to use.",
    )
    parser.add_argument(
        "--prompt",
        help="Research topic for headless usage. If omitted, asks interactively.",
    )
    parser.add_argument(
        "--download",
        choices=("ask", "all", "none"),
        default="ask",
        help=(
            "Download behavior after search: ask opens the paper picker, all "
            "downloads every result, none downloads nothing."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    topic = (args.prompt or "").strip()
    if not topic:
        topic = input("What research topic should I search on arXiv? ").strip()

    if not topic:
        raise SystemExit("Please provide a research topic.")

    result = search_arxiv(topic=topic, max_results=args.max_results, model=args.model)
    print(f"arXiv query: {result.query}\n\n{result.summary}")

    if not result.docs:
        return

    if args.download == "all":
        selected = set(range(len(result.docs)))
    elif args.download == "none":
        selected = set()
    else:
        selected = choose_papers_interactive(result.docs)

    output_dir = download_selected_papers(result, selected)
    if output_dir:
        print(f"\nDone. Files saved in: {output_dir}")


if __name__ == "__main__":
    main()
