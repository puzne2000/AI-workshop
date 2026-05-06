# arXiv Gemini Search

Small LangChain example that asks for a research topic, searches arXiv, and uses a Gemini chat model to summarize the most relevant papers.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The program reads credentials from `.env`:

```bash
GOOGLE_API_KEY="your-api-key"
GEMINI_MODEL="gemini-2.5-flash"
```

## Run

Interactive:

```bash
python arxiv_chatgpt_search.py
```

With a prompt:

```bash
python arxiv_chatgpt_search.py --prompt "diffusion models for medical image segmentation" --max-results 5
```

Headless without downloading:

```bash
python arxiv_chatgpt_search.py --prompt "diffusion models for medical image segmentation" --download none
```

Headless and download every result:

```bash
python arxiv_chatgpt_search.py --prompt "diffusion models for medical image segmentation" --download all
```

After the papers are found, use the arrow keys to move through the list:

- `Enter` selects or unselects the highlighted paper.
- `d` downloads the selected papers.
- `q` exits without downloading.

Downloaded PDFs are saved under `PDFs/<search-date-and-time>/`. That same folder also contains `search_prompt.md` with the original prompt, the generated arXiv query, and the selected paper metadata.

LangChain is the correct name. In current Python LangChain, Gemini support is imported from `langchain_google_genai`, while community retrievers such as arXiv are imported from `langchain_community`.
