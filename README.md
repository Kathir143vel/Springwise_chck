# Springwise Pipeline

LLM-based innovation article classification pipeline. Five sequential stages
clean, filter, tag, and extract structured data from raw innovation news articles.

```
raw Excel
   │
   ▼
   │
   ▼
innovation_filter   ── dual-flag: is_innovation + has_org_detail + QC signals
   │
   ▼
tech_tagger         ── tags 18 technology categories from artifacts/technology.json
   │
   ▼
pillar_classifier   ── classifies into 5 sustainability pillars / 28 sub-pillars
   │
   ▼
outputs/final output (technology_tagged.xlsx)
```

---

## Quick Start

```bash
# 1. Clone / unzip project
cd springwise_pipeline

# 2. Install
pip install -e ".[dev]"

# 3. Configure
cp .env.example .env
# Open .env and set: GROQ_API_KEY=gsk_...

# 4. Put your data in
cp your_articles.xlsx data/raw/

# 5. Run everything
./run.sh

# Or explicitly:
python run_pipeline.py --input data/raw/your_articles.xlsx
```

### Common run commands

```bash
# Full pipeline
./run.sh data/raw/articles.xlsx

# Resume a crashed run (skips stages with existing checkpoints)
./run.sh data/raw/articles.xlsx --resume

# Run only specific stages
./run.sh data/raw/articles.xlsx --stages pillar technology

# Run innovation_filter with a session cap of 100 rows (rate-limit safety)
./run.sh data/raw/articles.xlsx --stages innovation --session-limit 100

# Skip EDA plots (faster re-runs)
./run.sh data/raw/articles.xlsx --no-eda
```

---

## Project Structure

```
springwise_pipeline/
│
├── .env.example             # Copy to .env and fill in GROQ_API_KEY
├── .gitignore
├── run.sh                   # One-command launcher (chmod +x run.sh)
├── run_pipeline.py          # Main CLI orchestrator
├── pyproject.toml
├── README.md
│
├── config/
│   ├── __init__.py
│   └── settings.py          # Pydantic-settings; all config from .env
│
├── utils/
│   ├── __init__.py
│   ├── client.py            # build_chat_client / build_structured_client
│   ├── checkpoint.py        # save_checkpoint + save_excel + resume helpers
│   ├── retry.py             # Unified LLM retry with exponential back-off
│   └── logging_setup.py     # Loguru rotating log configuration
│
├── artifacts/
│   ├── __init__.py
│   ├── loader.py            # load_taxonomy() — shared by pillar and technology
│   ├── technology.json      # 18 technology tags (name / definition / boundary)
│   └── taxonomy.json        # 28 sustainability sub-pillars across 5 pillars
│
├── preprocessing/
│   └── __init__.py          # exposes: run_preprocessing
│
├── innovation_classifier/
│   ├── __init__.py          # exposes: run_innovation_classifier
│   ├── schemas.py           # InnovationVerdict re-export
│   ├── prompts.py           # Dual-Signal Intelligence Scout system prompt
│   ├── _helpers.py          # row-level processing helpers
│   └── classifier.py        # orchestrator (uses with_structured_output)
│
├── pillar_taxonomy_component/
│   ├── __init__.py          # exposes: run_pillar_classification
│   ├── prompts.py           # system prompt + build_human_message
│   ├── normalise.py         # raw JSON → validated result dict (+ confidence threshold)
│   ├── _helpers.py          # row-level processing helpers
│   └── classifier.py        # orchestrator
│
├── technology_component/
│   ├── __init__.py          # exposes: run_technology_component
│   ├── prompts.py           # system prompt + build_human_message
│   ├── normalise.py         # raw JSON → validated result dict
│   ├── _helpers.py          # row-level processing helpers
│   └── tagger.py            # orchestrator
│
│
├── data/
│   ├── raw/                 # PUT YOUR RAW EXCEL FILE HERE
│   └── intermediate/        # Auto-generated Parquet checkpoints (do not edit)
│       ├── 00_preprocessed.parquet
│       ├── 01_innovation_filtered.parquet
│       ├── 02_pillar_classified.parquet
│       ├── 03_tech_tagged.parquet
│
│
├── outputs/                 # All Excel outputs + logs
│   ├── 00_preprocessed.xlsx
│   ├── 01_innovation_filter.xlsx
│   ├── 02_pillar_classified.xlsx
│   ├── 03_tech_tagged.xlsx
│   └── final_deliverable.xlsx  ← FINAL DELIVERABLE
│   ├── eda_plots.png
│   ├── post_preprocessing_plots.png
│   └── pipeline.log
│
└── tests/
    ├── conftest.py
    ├── preprocessing/  test_cleaner.py
    ├── innovation/  test_innovation_filter.py
    ├── technology/  test_tagger.py, test_normalise.py
    ├── pillar/  test_normalise.py

```

---

## Column Contracts Between Stages

### Raw dataset input columns (already in your Excel file)
| Column | Description |
|--------|-------------|
| `batch_id` | Batch identifier |
| `scraper_id` | Integer scraper source ID |
| `content_hash` | Hash of raw content |
| `source_url` | Source domain URL |
| `article_url` | Full article URL |
| `article_title` | Article headline |
| `article_content` | Raw article body text |
| `article_published_date` | Publication date |
| `institution_type` | Type of publishing institution |

### Columns added by each stage
| Stage | Adds |
|-------|------|
| **preprocessing** | `article_id`, `source_type`, `classifier_input`, `language`, `is_empty`, `is_very_short`, `is_non_english` |
| **innovation** | `is_innovation`, `has_org_detail`, `organization_name`, `qc_signals`, `innov_reasoning`, `innov_error` |
| **pillar** | `pillar_tags`, `pillar_reasoning`, `pillar_not_found`, `pillar_error` |
| **technology** | `tech_tags`, `tech_reasoning`, `tech_not_found`, `tech_error` |


### Downstream filtering
 - **pillar and technology** each filter internally to `is_innovation == True` before processing.
- All rows from the previous stage are present in the output — unfiltered rows have empty tag columns.
 - The final `outputs/03_tech_tagged.xlsx` contains every row.

---

## Storage Strategy

| Location | Format | Purpose |
|----------|--------|---------|
| `data/raw/` | Excel (.xlsx) | Your raw input — place file here |
| `data/intermediate/` | Parquet (snappy) | Fast internal checkpoints between stages |
| `outputs/` | Excel (.xlsx) | Human-readable output per stage — updated every batch |

**All intermediate Parquet files are auto-generated** — you never need to touch them.
The Excel files in `outputs/` are the ones your teammates read and the final deliverable.

---

## Configuration Reference (`.env`)

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | — | **Required.** Your Groq API key. |
| `PIPELINE_MODEL` | `openai/gpt-oss-120b` | LLM model identifier. |
| `PIPELINE_TEMPERATURE` | `0.0` | Sampling temperature. |
| `PIPELINE_MAX_TOKENS` | `2000` | Max tokens per LLM response. |
| `PIPELINE_MAX_BODY_CHARS` | `9000` | Article truncation limit (chars). |
| `PIPELINE_MAX_RETRIES` | `3` | LLM retry budget per row. |
| `PIPELINE_RETRY_BASE_DELAY` | `15.0` | Base retry sleep (seconds). Doubles on rate-limit. |
| `PIPELINE_INTER_CALL_DELAY` | `1.0` | Pause between API calls (seconds). |
| `PIPELINE_BATCH_SIZE` | `5` | Checkpoint + Excel write frequency (rows). |
| `PIPELINE_DATA_DIR` | `data` | Root data directory. |
| `PIPELINE_OUTPUT_DIR` | `outputs` | Output and log directory. |
| `PIPELINE_TAXONOMY_PATH` | `artifacts/technology.json` | Tech taxonomy JSON. |
| `PIPELINE_PILLAR_TAXONOMY_PATH` | `artifacts/taxonomy.json` | Pillar taxonomy JSON. |
| `PIPELINE_LOG_LEVEL` | `INFO` | Log verbosity: DEBUG / INFO / WARNING / ERROR. |
| `PIPELINE_LOG_FILE` | `outputs/pipeline.log` | Rotating log file. |

---

## Resume / Fault Tolerance

The pipeline writes a Parquet checkpoint + Excel file after every `BATCH_SIZE` rows.
If a run crashes mid-stage:

```bash
./run.sh data/raw/articles.xlsx --resume
```

This skips any stage whose Parquet checkpoint already exists and loads from it,
then continues from the first stage without a checkpoint.

For **innovation_filter** specifically, the resume is row-level: rows with a non-null `is_innovation`
value are skipped automatically even without `--resume`.

---

## Testing

```bash
pytest                    # all tests
pytest tests/innovation/         # innovation filter only
pytest tests/technology/         # tech tagger only
pytest -v --tb=short      # verbose output
```

---

## Owner Map

| Stage | Owner | Key file |
|-------|-------|----------|
| preprocessing | A | `preprocessing/__init__.py` |
| innovation classifier | A | `innovation_classifier/classifier.py` |
| pillar taxonomy component | A | `pillar_taxonomy_component/classifier.py` |
| technology component | B | `technology_component/tagger.py` |
