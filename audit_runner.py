"""
audit_runner.py -- LabelCheck AI Headless Execution Layer

Zero Streamlit dependencies. Wrappable in FastAPI/Cloud Function for React frontend.

Public interface
----------------
  generate_signed_upload_url(filename, user_email, country, bucket, project_id)
      -> tuple[str, str]  # (signed_url, gcs_uri)

  run_audit(image_gcs_uri, country, sku, product_type, reviewer_email,
            has_annotation_layer, execution_mode, project_id)
      -> dict  # RE result dict; raises AuditError on failure

  write_audit_log(project_id, result, image_gcs_uri, reviewer_email)
      -> bool  # True = success, False = non-fatal failure

Environment variables
---------------------
  LABELCHECK_EXECUTION_MODE   : "local" | "remote"  (default: "local")
  LABELCHECK_RE_RESOURCE_NAME : Vertex AI RE resource name (required for remote)
  LABELCHECK_LOCATION         : Vertex AI region      (default: "us-central1")
  GOOGLE_CLOUD_PROJECT        : GCP project ID        (default: "your-gcp-project")
  LABELCHECK_STAGING_BUCKET   : GCS bucket name       (default: "your-staging-bucket")
"""

from __future__ import annotations

import datetime
import json
import os
import uuid
from typing import Any


class AuditError(Exception):
    """Raised by audit_runner on unrecoverable errors. Message is UI-safe."""


# ---------------------------------------------------------------------------
# GCS: Signed URL upload (project documentation — 3-step flow)
# ---------------------------------------------------------------------------

def generate_signed_upload_url(
    filename: str,
    user_email: str,
    country: str,
    bucket: str,
    project_id: str,
) -> tuple[str, str]:
    """
    Generate a GCS V4 Signed URL for a direct client-side HTTP PUT upload.

    Object path: {country}/{safe_email}/{uuid8}/{filename}
    URL valid for 15 minutes.

    NOTE: Requires a service account key for signing. Not usable with
    Application Default Credentials (user oauth tokens). For local dev
    use upload_direct_to_gcs() instead.

    Returns
    -------
    (signed_url, gcs_uri)
        signed_url : full HTTPS signed URL for the PUT request
        gcs_uri    : gs://{bucket}/{object_path} to pass to run_audit()
    """
    from google.cloud import storage

    safe_email = (
        user_email.replace("@", "_at_").replace(".", "_")
        if user_email else "anonymous"
    )
    run_uuid = str(uuid.uuid4())[:8]
    object_path = f"{country}/{safe_email}/{run_uuid}/{filename}"

    client = storage.Client(project=project_id)
    blob = client.bucket(bucket).blob(object_path)

    signed_url = blob.generate_signed_url(
        version="v4",
        expiration=datetime.timedelta(minutes=15),
        method="PUT",
        content_type="application/octet-stream",
    )
    return signed_url, f"gs://{bucket}/{object_path}"


def upload_direct_to_gcs(
    file_bytes: bytes,
    filename: str,
    user_email: str,
    country: str,
    bucket: str,
    project_id: str,
) -> str:
    """
    Upload file bytes directly to GCS using ADC credentials.

    Use this for local development instead of generate_signed_upload_url(),
    which requires a service account private key for signing.

    Returns
    -------
    gcs_uri : gs://{bucket}/{object_path}
    """
    from google.cloud import storage

    safe_email = (
        user_email.replace("@", "_at_").replace(".", "_")
        if user_email else "anonymous"
    )
    run_uuid = str(uuid.uuid4())[:8]
    object_path = f"{country}/{safe_email}/{run_uuid}/{filename}"

    client = storage.Client(project=project_id)
    blob = client.bucket(bucket).blob(object_path)
    blob.upload_from_string(file_bytes, content_type="application/octet-stream")
    return f"gs://{bucket}/{object_path}"


# ---------------------------------------------------------------------------
# Audit execution routing
# ---------------------------------------------------------------------------

def run_audit(
    image_gcs_uri: str,
    country: str,
    sku: str = "",
    product_type: str = "ALL",
    reviewer_email: str = "",
    has_annotation_layer: bool = False,
    execution_mode: str = os.environ.get("LABELCHECK_EXECUTION_MODE", "local"),
    project_id: str = "your-gcp-project",
) -> dict[str, Any]:
    """
    Run the full 6-agent compliance audit.

    Routes to local class instantiation or deployed Vertex AI RE based on
    execution_mode. Returns the same result dict shape regardless of mode.

    Raises
    ------
    AuditError
        On any unrecoverable failure. Message is safe to display in UI.
    """
    try:
        if execution_mode == "remote":
            return _run_remote(
                image_gcs_uri, country, sku, product_type,
                reviewer_email, has_annotation_layer, project_id,
            )
        return _run_local(
            image_gcs_uri, country, sku, product_type,
            reviewer_email, has_annotation_layer, project_id,
        )
    except AuditError:
        raise
    except Exception as exc:
        raise AuditError(f"Audit failed: {exc}") from exc


def _run_remote(
    image_gcs_uri: str,
    country: str,
    sku: str,
    product_type: str,
    reviewer_email: str,
    has_annotation_layer: bool,
    project_id: str,
) -> dict[str, Any]:
    """Call the deployed Vertex AI Reasoning Engine via SDK."""
    import vertexai
    from vertexai.preview import reasoning_engines

    resource_name = os.environ.get("LABELCHECK_RE_RESOURCE_NAME", "")
    if not resource_name:
        raise AuditError(
            "LABELCHECK_RE_RESOURCE_NAME is not set. "
            "Deploy the Reasoning Engine first and export this variable."
        )

    location = os.environ.get("LABELCHECK_LOCATION", "us-central1")
    vertexai.init(project=project_id, location=location)

    re = reasoning_engines.ReasoningEngine(resource_name)
    return re.query(
        image_gcs_uri=image_gcs_uri,
        country=country,
        sku=sku,
        product_type=product_type,
        reviewer_email=reviewer_email,
        has_annotation_layer=has_annotation_layer,
    )


def _run_local(
    image_gcs_uri: str,
    country: str,
    sku: str,
    product_type: str,
    reviewer_email: str,
    has_annotation_layer: bool,
    project_id: str,
) -> dict[str, Any]:
    """Instantiate LabelCheckReasoningEngine locally and run query()."""
    from reasoning_engine_app import LabelCheckReasoningEngine

    app = LabelCheckReasoningEngine(project_id=project_id)
    app.set_up()
    return app.query(
        image_gcs_uri=image_gcs_uri,
        country=country,
        sku=sku,
        product_type=product_type,
        reviewer_email=reviewer_email,
        has_annotation_layer=has_annotation_layer,
    )


# ---------------------------------------------------------------------------
# BigQuery: Audit_Log write
# ---------------------------------------------------------------------------

def write_audit_log(
    project_id: str,
    result: dict[str, Any],
    image_gcs_uri: str,
    reviewer_email: str,
) -> bool:
    """
    Append one row to the BQ Audit_Log table.

    Returns True on success, False on any error.
    This function never raises — callers should show a non-blocking warning
    if it returns False, but must still display the audit report to the user.
    """
    try:
        from google.cloud import bigquery
        from schemas.bq_schemas import DATASET_ID, TABLE_AUDIT_LOG

        client = bigquery.Client(project=project_id)
        table_ref = f"{project_id}.{DATASET_ID}.{TABLE_AUDIT_LOG}"

        row = {
            "run_id": result.get("run_id") or str(uuid.uuid4()),
            "image_gcs_path": image_gcs_uri,
            "user_email": reviewer_email or None,
            "country": result.get("country", ""),
            "product_sku": result.get("product_sku") or None,
            "timestamp": datetime.datetime.utcnow(),
            "overall_status": result.get("overall_status"),
            "csv_gcs_path": None,
            "agent_statuses": json.dumps(_extract_agent_statuses(result)),
            "full_report_json": json.dumps(result.get("checks", [])),
            "duration_seconds": result.get("duration_seconds"),
            "error_details": result.get("error") or None,
        }

        errors = client.insert_rows_json(table_ref, [row])
        return len(errors) == 0

    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning("write_audit_log failed: %s", exc)
        return False


def _extract_agent_statuses(result: dict[str, Any]) -> dict[str, str]:
    """Derive {agent_name: status} from the checks list for the BQ log row."""
    statuses: dict[str, str] = {}
    for check in result.get("checks", []):
        agent = check.get("source", "unknown")
        status = str(check.get("status", "UNKNOWN"))
        if agent not in statuses:
            statuses[agent] = status
        elif "SYSTEM_ERROR" in status:
            statuses[agent] = "SYSTEM_ERROR"
    return statuses
