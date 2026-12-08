"""
app.py -- LabelCheck AI Streamlit Dashboard

UAT tool only. The project spec mandates a React frontend — audit_runner.py is the
headless layer the React/FastAPI team will consume.

Run locally:
    streamlit run app.py

Required env vars (see README.md):
    GOOGLE_CLOUD_PROJECT       GCP project ID (default: your-gcp-project)
    LABELCHECK_STAGING_BUCKET  GCS bucket (default: your-staging-bucket)
    LABELCHECK_EXECUTION_MODE  local | remote (default: local)
    DEV_MODE                   true to show execution mode toggle
"""
from __future__ import annotations

import os
import threading
from collections import defaultdict
from typing import Any

import pandas as pd
import requests
import streamlit as st

from audit_runner import AuditError, generate_signed_upload_url, upload_direct_to_gcs, run_audit, write_audit_log

# ---------------------------------------------------------------------------
# Page config + CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="LabelCheck AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  [data-testid="stSidebar"] { background-color: #003DA5; }
  [data-testid="stSidebar"] * { color: white !important; }
  [data-testid="stSidebar"] .stTextInput input { color: #111 !important; }
  [data-testid="stSidebar"] .stSelectbox div[data-baseweb] { color: #111 !important; }
  .banner-compliant {
    background:#2e7d32;color:white;padding:1rem 2rem;border-radius:8px;
    font-size:1.4rem;font-weight:bold;text-align:center;margin-bottom:1rem;
  }
  .banner-noncompliant {
    background:#D0021B;color:white;padding:1rem 2rem;border-radius:8px;
    font-size:1.4rem;font-weight:bold;text-align:center;margin-bottom:1rem;
  }
  .banner-partial {
    background:#e65100;color:white;padding:1rem 2rem;border-radius:8px;
    font-size:1.4rem;font-weight:bold;text-align:center;margin-bottom:1rem;
  }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "your-gcp-project")
BUCKET     = os.environ.get("LABELCHECK_STAGING_BUCKET", "your-staging-bucket")
DEV_MODE   = os.environ.get("DEV_MODE", "false").lower() == "true"
DEFAULT_MODE = os.environ.get("LABELCHECK_EXECUTION_MODE", "local")

COUNTRIES = ["MY", "SG", "TH", "KH", "VN", "CN"]
PRODUCT_TYPES = [
    "ALL", "ENERGY_DRINK", "DAIRY", "ICE_CREAM", "ISOTONIC", "JUICE",
    "RTD_TEA", "WATER", "CARBONATED_SOFT_DRINK", "FLAVOURED_DRINK",
    "SNACKS", "CANNED_FOOD",
]
# project spec 12-column order
CSV_COLUMN_ORDER = [
    "image_name", "country", "source", "mandate", "observations",
    "status", "confidence_score", "golden_data_verification_flag",
    "spell_check", "hitl_required", "reasoning", "citation_links",
]
AGENT_DISPLAY = {
    "Agent_1_OCR":         "SA1 — OCR Extraction",
    "Agent_2_Website":     "SA2 — Regulatory Web",
    "Agent_3_Checklist":   "SA3 — SRA Checklist",
    "Agent_4_Specs":       "SA4 — Product Specs",
    "Agent_5_Competition": "SA5 — Competition",
    "Agent_6_Insights":    "SA6 — Insights",
}
AGENT_ORDER = list(AGENT_DISPLAY.keys())

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🔍 LabelCheck AI")
    st.caption("FMCG Client Packaging Compliance Dashboard")
    st.divider()

    country = st.selectbox("Country *", COUNTRIES, index=0)
    product_type = st.selectbox("Product Type", PRODUCT_TYPES, index=0)
    sku = st.text_input("SKU / Product Name", placeholder="e.g. ENERGYCAN-MY-240ML")
    reviewer_email = st.text_input("Reviewer Email", placeholder="user@client.com")
    has_annotation_layer = st.toggle(
        "Annotation Layer",
        value=False,
        help="Enable when artwork contains pt/mm callout annotations (SRA design comp).",
    )

    if DEV_MODE:
        st.divider()
        st.caption("⚙️ DEV MODE")
        execution_mode: str = st.radio(
            "Execution Mode",
            options=["local", "remote"],
            index=0 if DEFAULT_MODE == "local" else 1,
            horizontal=True,
        )
    else:
        execution_mode = DEFAULT_MODE

# ---------------------------------------------------------------------------
# Main area — header + uploader
# ---------------------------------------------------------------------------

st.title("LabelCheck AI — Packaging Compliance Dashboard")
st.caption(
    f"Powered by Vertex AI Gemini · Project: `{PROJECT_ID}` "
    f"· Mode: `{execution_mode}`"
)

uploaded_file = st.file_uploader(
    "Upload packaging artwork",
    type=["jpg", "jpeg", "png", "pdf"],
    help="Accepted formats: JPG, PNG, PDF",
)

run_clicked = st.button(
    "▶  Run Compliance Audit",
    type="primary",
    disabled=uploaded_file is None,
)

# ---------------------------------------------------------------------------
# Results renderer (defined before the execution block to avoid NameError
# when called inside the if run_clicked block below)
# ---------------------------------------------------------------------------

def _ordered_dataframe(checks: list[dict]) -> pd.DataFrame:
    """Return a DataFrame with columns in project spec 12-column order."""
    df = pd.DataFrame(checks)
    ordered = [c for c in CSV_COLUMN_ORDER if c in df.columns]
    extra = [c for c in df.columns if c not in CSV_COLUMN_ORDER]
    return df[ordered + extra]


def _render_results(
    result: dict[str, Any],
    *,
    bq_ok: bool,
) -> None:
    st.divider()

    # Overall status banner
    overall  = result.get("overall_status", "UNKNOWN")
    duration = result.get("duration_seconds", 0)
    total    = result.get("total_checks", 0)
    fail_cnt = result.get("fail_count", 0)
    warn_cnt = result.get("warn_count", 0)

    if overall == "COMPLIANT":
        st.markdown(
            f'<div class="banner-compliant">✓ COMPLIANT — {total} checks · {duration}s</div>',
            unsafe_allow_html=True,
        )
    elif overall == "NON_COMPLIANT":
        st.markdown(
            f'<div class="banner-noncompliant">✗ NON-COMPLIANT — {fail_cnt} violation(s) found</div>',
            unsafe_allow_html=True,
        )
    elif overall == "PARTIAL_SUCCESS":
        st.markdown(
            f'<div class="banner-partial">⚠ PARTIAL SUCCESS — {warn_cnt} item(s) need review</div>',
            unsafe_allow_html=True,
        )
    else:
        st.error(f"Audit returned unexpected status: {overall!r}")

    st.write("")

    # Per-agent breakdown (2 rows × 3 columns of st.metric)
    st.subheader("Per-Agent Breakdown")
    checks = result.get("checks", [])

    agent_checks: dict[str, list[dict]] = defaultdict(list)
    for chk in checks:
        agent_checks[chk.get("source", "unknown")].append(chk)

    cols = st.columns(3)
    for idx, agent_key in enumerate(AGENT_ORDER):
        data   = agent_checks.get(agent_key, [])
        n_all  = len(data)
        n_pass = sum(1 for c in data if c.get("status") == "PASS")
        n_fail = sum(1 for c in data if c.get("status") == "FAIL")
        n_warn = sum(1 for c in data if "WARN" in str(c.get("status", "")))

        with cols[idx % 3]:
            st.metric(
                label=AGENT_DISPLAY.get(agent_key, agent_key),
                value=f"{n_all} checks",
                delta=f"-{n_fail} FAIL" if n_fail > 0 else f"+{n_pass} PASS",
                delta_color="inverse" if n_fail > 0 else "normal",
            )
            if n_all > 0:
                st.caption(f"PASS {n_pass}  ·  WARN {n_warn}  ·  FAIL {n_fail}")

    st.write("")

    # Full 12-column report in collapsible expander
    with st.expander("View Full 12-Column Compliance Report", expanded=False):
        if checks:
            df = _ordered_dataframe(checks)

            def _row_style(row: pd.Series) -> list[str]:
                s = str(row.get("status", ""))
                if s == "FAIL":
                    return ["background-color:#ffebee"] * len(row)
                if "WARN" in s:
                    return ["background-color:#fff8e1"] * len(row)
                return [""] * len(row)

            st.dataframe(
                df.style.apply(_row_style, axis=1),
                use_container_width=True,
                height=420,
            )
        else:
            st.info("No check data returned.")

    # CSV download button
    if checks:
        csv_bytes = _ordered_dataframe(checks).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇  Download 12-Column CSV Report",
            data=csv_bytes,
            file_name=(
                f"LabelCheck_{result.get('image_name', 'audit')}"
                f"_{result.get('country', '')}"
                f"_{result.get('run_id', '')}.csv"
            ),
            mime="text/csv",
        )

    # BQ audit log status badge
    if bq_ok:
        st.success(
            f"✓ Audit log saved to BigQuery  ·  run_id: `{result.get('run_id', 'N/A')}`"
        )
    else:
        st.warning(
            "⚠ Audit log write failed — report above is still valid. "
            "Check BigQuery permissions."
        )


# ---------------------------------------------------------------------------
# Audit execution
# ---------------------------------------------------------------------------

if run_clicked and uploaded_file is not None:

    # ── Step 1: Upload artwork to GCS ────────────────────────────────────
    # Local mode: upload directly via ADC (signed URLs require a service
    # account key and cannot be generated with user oauth tokens).
    # Remote mode: use signed URL so the React frontend can upload directly
    # from the browser without routing bytes through the server.
    gcs_uri = ""
    try:
        file_bytes = uploaded_file.read()
        with st.status("Uploading artwork to GCS...", expanded=True) as upload_status:
            if execution_mode == "local":
                st.write(f"Uploading `{uploaded_file.name}` ({len(file_bytes):,} bytes) via direct GCS write...")
                gcs_uri = upload_direct_to_gcs(
                    file_bytes=file_bytes,
                    filename=uploaded_file.name,
                    user_email=reviewer_email or "anonymous",
                    country=country,
                    bucket=BUCKET,
                    project_id=PROJECT_ID,
                )
            else:
                st.write("Requesting secure upload URL...")
                signed_url, gcs_uri = generate_signed_upload_url(
                    filename=uploaded_file.name,
                    user_email=reviewer_email or "anonymous",
                    country=country,
                    bucket=BUCKET,
                    project_id=PROJECT_ID,
                )
                st.write(f"Uploading `{uploaded_file.name}` ({len(file_bytes):,} bytes)...")
                resp = requests.put(
                    signed_url,
                    data=file_bytes,
                    headers={"Content-Type": "application/octet-stream"},
                    timeout=120,
                )
                resp.raise_for_status()
            upload_status.update(
                label=f"✓ Uploaded to `{gcs_uri}`", state="complete", expanded=False
            )
    except Exception as exc:
        st.error(f"Upload failed: {exc}")
        st.stop()

    # ── Step 2: Run audit with elapsed timer ──────────────────────────────
    result_holder: dict[str, Any] = {}
    error_holder:  dict[str, str] = {}

    def _audit_thread() -> None:
        try:
            result_holder["result"] = run_audit(
                image_gcs_uri=gcs_uri,
                country=country,
                sku=sku,
                product_type=product_type,
                reviewer_email=reviewer_email,
                has_annotation_layer=has_annotation_layer,
                execution_mode=execution_mode,
                project_id=PROJECT_ID,
            )
        except AuditError as exc:
            error_holder["error"] = str(exc)

    mode_label = (
        "Vertex AI Reasoning Engine" if execution_mode == "remote" else "local engine"
    )

    audit_thread = threading.Thread(target=_audit_thread, daemon=True)
    audit_thread.start()

    with st.spinner(f"⏳ Auditing packaging via {mode_label}..."):
        audit_thread.join()

    if "error" in error_holder:
        st.error(f"Audit failed: {error_holder['error']}")
        st.stop()

    result = result_holder.get("result", {})
    bq_ok = write_audit_log(
        project_id=PROJECT_ID,
        result=result,
        image_gcs_uri=gcs_uri,
        reviewer_email=reviewer_email,
    )
    _render_results(result, bq_ok=bq_ok)
