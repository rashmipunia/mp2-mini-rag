# MP2 · Mini-RAG — Ask Your Documents

A retrieval-augmented generation (RAG) pipeline that answers questions about
**LIC's Jeevan Utsav (Plan 771)** from its sales brochure, citing the brochure
part, section and page for every answer. Built for the IIT Roorkee Agentic AI /
RAG programme, Week 9 Mini-Project 2, and continuing the Plan 771 domain from
Mini-Project 1.

Built with the `openai` and `qdrant-client` libraries directly (no LangChain or
LlamaIndex): `gpt-4o-mini` for answers, `text-embedding-3-small` for embeddings,
Qdrant for vector storage, PyMuPDF for parsing.

```
corpus/*.pdf → parse_document → chunk_recursive → scrub_pii → enrich_metadata → embed → Qdrant
                                                                                          ↓
                                       question → embed → retrieve top-3 → grounded answer + citations
```

## How it follows the course

| Stage | Where | Course week |
|---|---|---|
| Parse PDFs page by page with PyMuPDF; skip pages with no text layer | `ingestion.parse_document` | W8 S2 |
| Structure-aware: brochure headings ("10. REVIVAL:") become sections; no chunk mixes two sections | `ingestion.parse_document`, `mp2_rag.chunk_document` | W8 S2 |
| Recursive chunking, target 500 / max 800 characters | `ingestion.chunk_recursive` | W8 S2 (max_size fix from W9) |
| PII scrubbing between chunking and embedding, logged as `has_pii` / `pii_types` | `ingestion.scrub_pii` | W9 S2 |
| Metadata on every chunk: `source`, `doc_type`, `section`, `page`, `date`, `chunk_id` + `kb_version`, `has_pii`, `pii_types`, `title` | `ingestion.enrich_metadata` | W8 S2 + W9 |
| Idempotent ingest: point ID = deterministic `chunk_id`, so re-running never duplicates | `mp2_rag.ingest_chunks` | W8 S2 |
| Qdrant (local on-disk mode), cosine distance | `mp2_rag.setup_collection` | W8 S1 |
| Grounded prompt: rules in the system message, retrieved chunks in the user message inside `<retrieved_context>`, refusal when not found, citations | `mp2_rag.answer` | W5 / W7 |
| KPIs: source match, latency, cost per query | `mp2_rag.answer`, `make_qa_report.py` | W4 / W7 |

## Corpus

This project uses its own corpus instead of the default Sherlock Holmes stories, as the brief allows.

| File | Brochure pages | Covers |
|---|---|---|
| `01_overview_eligibility.pdf` | 1–4 | Key features, eligibility, death benefit |
| `02_benefits_riders.pdf` | 5–9 | Regular/Flexi Income Benefit, Table 1, Guaranteed Additions, riders |
| `03_premiums_revival_paidup.pdf` | 10–14 | Premium modes, grace period, sample premiums, rebates, revival, paid-up value |
| `04_surrender_loan_freelook.pdf` | 15–19 | Surrender, policy loan, taxes, free look, suicide exclusion |
| `05_termination_illustrations.pdf` | 20–25 | Forfeiture, termination, benefit illustrations |
| `06_grievance_legal.pdf` | 26–32 | Grievance redressal, Sections 45 and 41, about LIC |

**Source:** the publicly available sales brochure of LIC's Jeevan Utsav (UIN 512N363V02),
published by Life Insurance Corporation of India at
<https://licindia.in/web/guest/lic-s-jeevan-utsav2>, split into 6 parts by page range.
Used for educational purposes only. This project is not affiliated with LIC, and nothing
here is financial advice; always refer to the official policy document.

Only the brochure is used (not the policy document or the Customer Information Sheet),
because those repeat the same clauses almost word for word. Duplicate text would make
the validator's single-file source-match check unreliable.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env          # then put your OPENAI_API_KEY in .env
```

No Qdrant server is needed: the script uses Qdrant's local on-disk mode in
`./qdrant_data`. To use Qdrant Cloud or Docker instead, set `QDRANT_URL` (and
`QDRANT_API_KEY`) in `.env`.

## Run

```bash
python mp2_rag.py ingest      # parse → chunk → scrub PII → metadata → embed → store (safe to re-run)
python mp2_rag.py ask         # interactive Q&A; empty line to exit
python mp2_rag.py validate    # 2 predefined + 3 learner questions, source-match check
python make_qa_report.py      # writes mp2_qa_pairs.md: all 5 answers with citations, latency, cost
```

## Files

| File | What |
|---|---|
| `mp2_rag.py` | Entry point: the 7 pipeline functions, plus the provided validation harness and CLI |
| `ingestion.py` | The W8/W9 ingestion steps imported by `mp2_rag.py` |
| `make_qa_report.py` | Runs the 5 questions and writes `mp2_qa_pairs.md` |
| `corpus/` | The 6 brochure parts (PDF) |
| `data/predefined_questions.jsonl` | 2 validation questions written for this corpus |
| `data/learner_questions.jsonl` | My 3 questions |
| `mp2_validation.txt` | Output of `python mp2_rag.py validate` |
| `mp2_qa_pairs.md` | The 5 Q&A pairs with generated answers and citations |
| `mp2_reflection.md` | Reflection: what worked, what didn't, what I'd change, one surprise |

## Changes from the starter template

- **Qdrant calls:** `recreate_collection` and `search` are deprecated in current
  `qdrant-client`, so the script uses `collection_exists` / `delete_collection` /
  `create_collection` and `query_points`.
- **Qdrant local mode:** the script uses local on-disk mode (`path=`), so no server
  is needed. In-memory mode would not work, because `ingest` and `ask` run as
  separate processes.
- **PDF parsing:** the pipeline parses PDFs itself, with PyMuPDF and a separate
  `ingestion.py` module, so `load_corpus` reads `*.pdf` instead of `*.txt`.
- **PII scrubbing:** uses only the regex layer from W9. Presidio NER needs a
  ~500 MB spaCy model, and the brochure has no customer names. A domain rule keeps
  numbers inside numeric tables: the PHONE regex was redacting benefit-illustration
  figures.
- **Environment loading:** `.env` is loaded with `python-dotenv`, and stdout is set
  to UTF-8 so `validate > mp2_validation.txt` works on Windows.
- **Unchanged harness:** the validation harness and the CLI are unchanged, as the
  starter instructs. The `ask` banner therefore still says "Sherlock Holmes corpus".
