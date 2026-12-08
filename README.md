# Packaging Compliance AI

A multi-agent AI system for auditing product label artwork against regulatory requirements, product specifications, and competitive benchmarks. Built on **Vertex AI Gemini 2.5** with support for both local execution and Vertex AI Reasoning Engine deployment.

## Architecture

```
app.py (Streamlit dashboard)
    │
    └── audit_runner.py  (headless execution layer — wrappable in FastAPI)
              │
              ├── GCS Signed URL  (artwork upload)
              │
              ├── run_audit()
              │       │
              │       ├── Agent 1: OCR + font-size pre-compute
              │       ├── Agent 2: Regulatory web rules
              │       ├── Agent 3: SRA checklist (category-grouped)
              │       ├── Agent 4: Product spec verification
              │       ├── Agent 5: Competitive benchmarking
              │       └── Agent 6: Design insights & recommendations
              │
              └── write_audit_log()  ──►  BigQuery (Audit_Log)
```

Supports two execution modes:
- **Local** — runs agents in-process (fast iteration, no Vertex AI RE quota)
- **Remote** — delegates to a deployed Vertex AI Reasoning Engine (production-ready, scalable)

## Features

- **6-agent pipeline** covering OCR, regulatory rules, checklist, specs, competition, and insights
- **Vertex AI Reasoning Engine** deployment support — full SDK integration with `reasoning_engine_app.py`
- **Pydantic models** for all agent inputs/outputs — strict schema enforcement
- **BigQuery audit logging** — every audit run is persisted with full agent outputs
- **GCS signed URL uploads** — artworks uploaded securely without exposing bucket credentials
- **Streamlit UAT dashboard** — upload artwork, select country/category, view results
- **CLI mode** — headless execution for CI or batch processing
- **Mock mode** — run without GCP (`--mock-all`) for local development and demos

## Tech Stack

- Python 3.11, Streamlit
- Google Vertex AI — Gemini 2.5 Flash, Reasoning Engine
- Google BigQuery, Cloud Storage
- Pydantic v2, `google-cloud-aiplatform`

## Project Structure

```
├── app.py                       Streamlit UAT dashboard
├── audit_runner.py              Headless execution layer (GCS + RE + BQ)
├── main.py                      CLI orchestrator
├── reasoning_engine_app.py      Vertex AI RE application class
├── deploy_reasoning_engine.py   RE deployment script
├── agents/
│   ├── _base.py                 BaseAgent (LLM retry, batching)
│   ├── _tools.py                Shared tool definitions (BQ, GCS)
│   ├── agent_1_ocr.py           OCR + font-size extraction
│   ├── agent_2_website.py       Regulatory web rules checker
│   ├── agent_3_checklist.py     Checklist compliance (from BigQuery rules)
│   ├── agent_4_specs.py         Product spec verification
│   ├── agent_5_competition.py   Competitive benchmarking
│   └── agent_6_insights.py      Design recommendations
├── compilers/
│   ├── checklist_compiler.py    Populates Checklist_Rules BigQuery table
│   ├── specs_compiler.py        Populates product specs data
│   └── web_compiler.py          Populates Web_Rules BigQuery table
├── core/
│   └── vision_prep.py           Vision API pre-processing
├── schemas/
│   ├── pydantic_models.py       All Pydantic models
│   └── bq_schemas.py            BigQuery table schemas
├── data/
│   ├── web_rules_MY.md          Malaysia regulatory rules (example)
│   └── web_rules_SG.md          Singapore regulatory rules (example)
├── scripts/
│   └── seed_test_data.py        Seed BigQuery with test checklist data
├── Dockerfile
└── requirements.txt
```

## Setup

### Prerequisites

- Python 3.11+
- GCP project with Vertex AI, GCS, BigQuery APIs enabled
- Application Default Credentials: `gcloud auth application-default login`

### Install

```bash
git clone https://github.com/dljx/packaging-compliance-ai.git
cd packaging-compliance-ai
pip install -r requirements.txt
```

### Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GOOGLE_CLOUD_PROJECT` | Yes | `your-gcp-project` | GCP project ID |
| `LABELCHECK_STAGING_BUCKET` | Yes | `your-staging-bucket` | GCS bucket for artwork uploads |
| `LABELCHECK_EXECUTION_MODE` | No | `local` | `local` or `remote` |
| `LABELCHECK_RE_RESOURCE_NAME` | If remote | — | Vertex AI RE resource path |
| `LABELCHECK_LOCATION` | No | `us-central1` | Vertex AI region |
| `DEV_MODE` | No | `false` | Show mode toggle in sidebar |

### Run Dashboard

```bash
export GOOGLE_CLOUD_PROJECT=your-gcp-project
export LABELCHECK_STAGING_BUCKET=your-staging-bucket
export LABELCHECK_EXECUTION_MODE=local
streamlit run app.py
```

Open http://localhost:8501

### Run CLI Audit

```bash
python main.py --mock-all                    # full demo, no GCP
python main.py --mock-vision --country MY    # mock vision + live agents
python main.py --image gs://bucket/art.jpg --country MY
```

## BigQuery Setup

The system uses three BigQuery tables:

| Table | Purpose |
|-------|---------|
| `Checklist_Rules` | Regulatory checklist items per category/country |
| `Web_Rules` | Active web-sourced regulatory rules |
| `Audit_Log` | Full audit results per run |

Seed the checklist table:
```bash
python scripts/seed_test_data.py
```

## Deploy to Vertex AI Reasoning Engine

```bash
python deploy_reasoning_engine.py \
  --project your-gcp-project \
  --bucket gs://your-staging-bucket
```

Copy the printed resource name into `LABELCHECK_RE_RESOURCE_NAME`.

## Deploy to Cloud Run

```bash
PROJECT=your-gcp-project
REGION=us-central1
IMAGE=gcr.io/$PROJECT/packaging-compliance-ai:latest

docker build -t $IMAGE .
docker push $IMAGE

gcloud run deploy packaging-compliance-ai \
  --image $IMAGE \
  --region $REGION \
  --set-env-vars GOOGLE_CLOUD_PROJECT=$PROJECT \
  --set-env-vars LABELCHECK_STAGING_BUCKET=your-staging-bucket \
  --set-env-vars LABELCHECK_EXECUTION_MODE=remote \
  --set-env-vars LABELCHECK_RE_RESOURCE_NAME=projects/.../reasoningEngines/...
```

## License

MIT
