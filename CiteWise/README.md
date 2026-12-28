# CiteWise — Source-grounded document intelligence

> Ask the document. See the evidence.

CiteWise is an AI-assisted, local-first educational portfolio prototype for document question answering. It retrieves relevant text from public guidance or uploaded PDF/TXT documents and shows the evidence with citations. It is not a production system or proof of professional experience.

## Features

- **Retrieval:** word and character n-gram TF-IDF, cosine ranking, relevance threshold, and abstention when evidence is insufficient.
- **Ingestion:** text-based PDF and TXT, overlapping chunks, page metadata, input limits, in-memory collections.
- **Grounded answers:** offline extractive mode; optional per-request OpenAI generation with structured citation-ID validation and extractive fallback.
- **Observability:** request-mode and latency counters, no persistent question log.
- **Quality:** 19 passing local unit/API tests and 17 curated development evaluation cases (13 supported, 4 unrelated). Development fixture scores are not independent benchmarks; the live LLM provider was not tested.

## Running locally

From this folder, using Python 3.11+:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8765
```

Open http://127.0.0.1:8765 to use the interface. The OpenAPI docs are at /docs. Try a supported question, an unrelated question, and upload a non-sensitive text-based PDF. Use Ctrl+C to stop and clear the in-memory collections.

## Architecture

Browser → FastAPI → PDF/TXT chunks with page metadata → TF-IDF retrieval (78% word and 22% character) → threshold and evidence selection → cited extractive answer or optional generation → source citations and latency. The relevance threshold is heuristic, not a calibrated probability. Citation validation checks IDs, not semantic entailment.

## Optional OpenAI generation

Install `requirements-llm.txt`, configure `OPENAI_MODEL` and `OPENAI_API_KEY` securely in your own environment, then restart the service. Never commit credentials. When available, the optional checkbox sends the specified question and retrieved passages to the configured provider. Do not upload sensitive or confidential data.

## Testing

```bash
python -m unittest discover -s tests -v
python evaluate.py
node --check static/app.js
```

See `data/evaluation.json` and `data/evaluation_results.json`. The curated fixture tests retrieval ranking, recall, and abstention; it does not represent real-world accuracy. The example CI workflow is provided as a standalone-repository template, not an active workflow in this portfolio folder.

## Sources and limitations

The sample dataset consists of original paraphrased NYC TLC public guidance; each passage links to its official source. No personal records are included. This is not an official city service, legal advice, or live license lookup. No OCR, multi-user authentication, or production hosting is provided. The app binds to localhost; its in-memory data is not a shared-server access-control boundary. Dependencies: FastAPI, Uvicorn, scikit-learn, pypdf, python-multipart, httpx, and optionally the OpenAI SDK (see their respective licenses).

## Interview discussion

Explain retrieval versus generation, ranking and threshold trade-offs, page citations, abstention, structured validation and fallback, independent evaluation, and production privacy considerations.
