# RAG Short Course

This repository contains a compact teaching example for building and querying a RAG pipeline over a protocol `.docx` file.

The pipeline in `rag_llm_tools.py` does the following:
- parses a protocol Word document by headings and tables
- chunks the document while preserving structure
- builds local Hugging Face embeddings with `sentence-transformers/all-mpnet-base-v2`
- combines dense retrieval with BM25-style lexical retrieval
- uses Gemini 2.5 Flash for answer generation
- persists the index locally for faster repeated runs

## Files

- `rag_llm_tools.py`: main script for building, loading, and querying the RAG
- `57_Zinc-acceptability-sample-protocol_August2020.docx`: sample protocol
- `RAG_short_course_workflow.docx`: course handout

## Prerequisites

- Python 3.10+
- a Gemini API key
- internet access on the first run so Hugging Face can download the embedding model

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv myenv
source myenv/bin/activate
```

Install dependencies:

```bash
python3 -m pip install --upgrade pip
pip install -r requirements.txt
```

Set your Gemini API key:

```bash
export GEMINI_API_KEY="your-key-here"
```

Optional overrides:

```bash
export GEMINI_MODEL="gemini-2.5-flash"
export HF_EMBED_MODEL="sentence-transformers/all-mpnet-base-v2"
```

## Protocol File

The script first looks for `updated_protocol.docx`.

If that file is not present, it tries to auto-discover a matching protocol `.docx` in the current folder.

You can also pass a protocol explicitly:

```bash
python3 rag_llm_tools.py --mode retrieve --protocol "/full/path/to/protocol.docx" --query "What is the study design?"
```

## Usage

### 1. Retrieval only

Use this mode to inspect the top retrieved chunks.

```bash
python3 rag_llm_tools.py --mode retrieve --query "What is the study design?"
```

### 2. Full RAG answer

Use this mode to retrieve context and generate a final answer with Gemini.

```bash
python3 rag_llm_tools.py --mode rag_answer --query "What is the study design?"
```

To also print the retrieved chunks:

```bash
python3 rag_llm_tools.py --mode rag_answer --query "What is the study design?" --show-sources
```

### 3. LLM with retrieved context

Use this mode for prompt-based experiments after retrieval.

```bash
python3 rag_llm_tools.py --mode llm_with_context --prompt "Summarize the inclusion criteria in 2 bullet points."
```

## What Happens on First Run

On the first run, the script will:
- parse the protocol `.docx`
- create chunks with section metadata
- download the Hugging Face embedding model if needed
- compute embeddings
- build the local retrieval index
- save the index into `protocol_rag_index_store`
- save embedding cache into `paragraph_embs_cache.pkl`

Later runs load the saved index instead of rebuilding it.

## Example Demo Commands

```bash
python3 rag_llm_tools.py --mode retrieve --query "What is the study design?"
python3 rag_llm_tools.py --mode rag_answer --query "What is the exact text in the STUDY DESIGN field? Return it verbatim."
python3 rag_llm_tools.py --mode llm_with_context --prompt "Summarize the study population in one sentence."
```

## Common Issues

### Gemini API key not set

```bash
export GEMINI_API_KEY="your-key"
```

### Hugging Face model fails on first run

Make sure the machine has internet access so the embedding model can download.

### Wrong protocol file is used

Pass the protocol path explicitly with `--protocol`.

### Answers are too vague

Use more precise prompts, for example:

```bash
What is the exact text in the STUDY DESIGN field? Return it verbatim.
```

## Notes for Teaching

This is intentionally a compact teaching example rather than a large framework. It is useful for short courses because students can inspect the entire RAG pipeline in one script:
- ingestion
- chunking
- embeddings
- hybrid retrieval
- generation
- persistence
