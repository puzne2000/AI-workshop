from __future__ import annotations

import argparse
import os
from typing import Iterable

from langchain_community.retrievers import ArxivRetriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


QUERY_PROMPT = ChatPromptTemplate.from_messages(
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

SUMMARY_PROMPT = ChatPromptTemplate.from_messages(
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


def require_openai_key() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit(
            "Missing OPENAI_API_KEY. Set it first, for example:\n"
            'export OPENAI_API_KEY="your-api-key"'
        )


def format_metadata(metadata: dict) -> str:
    fields = [
        ("Title", metadata.get("Title")),
        ("Authors", metadata.get("Authors")),
        ("Published", metadata.get("Published")),
        ("Entry ID", metadata.get("Entry ID")),
    ]
    return "\n".join(f"{label}: {value}" for label, value in fields if value)


def format_docs(docs: Iterable[Document]) -> str:
    formatted = []
    for index, doc in enumerate(docs, start=1):
        excerpt = doc.page_content.strip().replace("\n", " ")
        if len(excerpt) > 1200:
            excerpt = f"{excerpt[:1200]}..."
        formatted.append(
            f"Paper {index}\n{format_metadata(doc.metadata)}\nAbstract/excerpt: {excerpt}"
        )
    return "\n\n".join(formatted)


def build_llm(model: str, temperature: float) -> ChatOpenAI:
    return ChatOpenAI(model=model, temperature=temperature)


def search_arxiv(topic: str, max_results: int, model: str) -> str:
    require_openai_key()

    llm = build_llm(model=model, temperature=0)
    query_chain = QUERY_PROMPT | llm | StrOutputParser()
    query = query_chain.invoke({"topic": topic}).strip()

    retriever = ArxivRetriever(
        load_max_docs=max_results,
        load_all_available_meta=True,
        get_full_documents=False,
    )
    docs = retriever.invoke(query)

    if not docs:
        return f"No arXiv papers found for query: {query}"

    summary_chain = SUMMARY_PROMPT | llm | StrOutputParser()
    summary = summary_chain.invoke(
        {
            "topic": topic,
            "query": query,
            "papers": format_docs(docs),
        }
    )
    return f"arXiv query: {query}\n\n{summary}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search arXiv papers from a user prompt using LangChain and ChatGPT."
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Research topic. If omitted, the program asks interactively.",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=5,
        help="Maximum number of arXiv papers to retrieve.",
    )
    parser.add_argument(
        "--model",
        default="gpt-4.1-mini",
        help="OpenAI chat model to use.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    topic = " ".join(args.prompt).strip()
    if not topic:
        topic = input("What research topic should I search on arXiv? ").strip()

    if not topic:
        raise SystemExit("Please provide a research topic.")

    print(search_arxiv(topic=topic, max_results=args.max_results, model=args.model))


if __name__ == "__main__":
    main()
