# arXiv ChatGPT Search

Small LangChain example that asks for a research topic, searches arXiv, and uses an OpenAI chat model to summarize the most relevant papers.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY="your-api-key"
```

## Run

Interactive:

```bash
python arxiv_chatgpt_search.py
```

With a prompt:

```bash
python arxiv_chatgpt_search.py "diffusion models for medical image segmentation" --max-results 5
```

LangChain is the correct name. In current Python LangChain, OpenAI support is imported from `langchain_openai`, while community retrievers such as arXiv are imported from `langchain_community`.
