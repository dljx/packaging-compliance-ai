"""
deploy_reasoning_engine.py -- Deploy LabelCheck AI to Vertex AI Reasoning Engine

Usage
-----
  # Full deploy (build wheel + upload + create RE)
  python deploy_reasoning_engine.py --project your-gcp-project --bucket gs://your-staging-bucket

  # Update an existing RE (re-deploy without creating a new resource)
  python deploy_reasoning_engine.py --project your-gcp-project --bucket gs://your-staging-bucket \\
      --resource-name projects/123/locations/us-central1/reasoningEngines/456

  # Dry run (print config without deploying)
  python deploy_reasoning_engine.py --project your-gcp-project --bucket gs://your-staging-bucket --dry-run

Prerequisites
-------------
  pip install google-cloud-aiplatform[reasoningengine,langchain] build
  gcloud auth application-default login
  gcloud config set project your-gcp-project

What this script does
---------------------
  1. Builds labelcheck-ai as a .whl via `python -m build --wheel`
  2. Calls vertexai.preview.reasoning_engines.ReasoningEngine.create()
     with the LabelCheckReasoningEngine class + wheel as extra_packages
  3. Prints the deployed resource name for use in query calls

RE pricing note
---------------
  Vertex AI RE charges per request (not per hour). Cold-start adds ~15s
  to the first request after inactivity; subsequent requests reuse the
  warm instance.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DISPLAY_NAME = "labelcheck-ai-engine"
_DESCRIPTION = (
    "FMCG Client LabelCheck AI — 6-agent packaging compliance reasoning engine. "
    "Checks artwork labels against SRA checklists, regulatory rules, "
    "product specs, and competitive benchmarks."
)
_DEFAULT_LOCATION = "us-central1"
_REQUIREMENTS = [
    "google-cloud-aiplatform[reasoningengine,langchain]>=1.60.0",
    "google-cloud-vision>=3.7.0",
    "google-cloud-bigquery>=3.41.0",
    "google-cloud-storage>=2.18.0",
    "langchain-google-vertexai>=3.0.0",
    "langchain-core>=0.3.0",
    "pydantic>=2.0.0,<3.0.0",
    "tenacity>=9.0.0",
    "pdfplumber>=0.11.0",
    "python-dateutil>=2.9.0",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_wheel() -> str:
    """Build the labelcheck-ai wheel. Returns path to the .whl file."""
    repo_root = Path(__file__).parent
    print("[deploy] Building wheel...")
    result = subprocess.run(
        [sys.executable, "-m", "build", "--wheel", str(repo_root)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError("Wheel build failed — see stderr above.")

    dist_dir = repo_root / "dist"
    wheels = sorted(dist_dir.glob("labelcheck_ai-*.whl"))
    if not wheels:
        raise FileNotFoundError(f"No wheel found in {dist_dir}")

    wheel_path = str(wheels[-1])
    print(f"[deploy] Wheel built: {wheel_path}")
    return wheel_path


def _deploy(
    project_id: str,
    location: str,
    staging_bucket: str,
    agent_model: str,
    extra_packages: list[str],
    resource_name: str | None,
    dry_run: bool,
) -> None:
    """Create or update a Vertex AI Reasoning Engine."""
    import vertexai
    from vertexai.preview import reasoning_engines

    from reasoning_engine_app import LabelCheckReasoningEngine

    vertexai.init(project=project_id, location=location, staging_bucket=staging_bucket)

    app = LabelCheckReasoningEngine(
        project_id=project_id,
        location=location,
        staging_bucket=staging_bucket,
        agent_model=agent_model,
    )

    config = {
        "reasoning_engine": app,
        "display_name": _DISPLAY_NAME,
        "description": _DESCRIPTION,
        "requirements": _REQUIREMENTS,
        "extra_packages": extra_packages,
    }

    if dry_run:
        print("[deploy] DRY RUN — would deploy with config:")
        for k, v in config.items():
            if k != "reasoning_engine":
                print(f"  {k}: {v}")
        print("[deploy] DRY RUN complete. Pass --no-dry-run to deploy.")
        return

    if resource_name:
        # Update existing RE
        print(f"[deploy] Updating existing RE: {resource_name}")
        re = reasoning_engines.ReasoningEngine(resource_name)
        re.update(**config)
        print(f"[deploy] Updated: {re.resource_name}")
    else:
        # Create new RE
        print("[deploy] Creating new Reasoning Engine (this may take ~3-5 min)...")
        re = reasoning_engines.ReasoningEngine.create(**config)
        print(f"[deploy] Created: {re.resource_name}")

    print()
    print("=" * 60)
    print("Deployment complete.")
    print(f"Resource name : {re.resource_name}")
    print()
    print("Test query:")
    print(f'  re = reasoning_engines.ReasoningEngine("{re.resource_name}")')
    print('  result = re.query(')
    print('      image_gcs_uri="gs://your-bucket/artwork.jpg",')
    print('      country="MY",')
    print('      sku="your-product-sku",')
    print('      product_category="ALL",')
    print('  )')
    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deploy LabelCheck AI to Vertex AI Reasoning Engine"
    )
    parser.add_argument(
        "--project", required=True,
        help="GCP project ID (e.g. your-gcp-project)"
    )
    parser.add_argument(
        "--bucket", required=True,
        help="GCS staging bucket URI (e.g. gs://your-staging-bucket)"
    )
    parser.add_argument(
        "--location", default=_DEFAULT_LOCATION,
        help=f"Vertex AI region (default: {_DEFAULT_LOCATION})"
    )
    parser.add_argument(
        "--model", default="gemini-2.5-flash",
        help="Gemini model ID for runtime agents (default: gemini-2.5-flash)"
    )
    parser.add_argument(
        "--resource-name", default=None,
        help="Existing RE resource name to update (omit to create new)"
    )
    parser.add_argument(
        "--skip-build", action="store_true",
        help="Skip wheel build (use existing wheel in dist/)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print deployment config without deploying"
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if args.skip_build:
        repo_root = Path(__file__).parent
        wheels = sorted((repo_root / "dist").glob("labelcheck_ai-*.whl"))
        if not wheels:
            print("[deploy] No wheel found in dist/ — run without --skip-build first.")
            sys.exit(1)
        wheel_path = str(wheels[-1])
        print(f"[deploy] Using existing wheel: {wheel_path}")
    else:
        wheel_path = _build_wheel()

    _deploy(
        project_id=args.project,
        location=args.location,
        staging_bucket=args.bucket,
        agent_model=args.model,
        extra_packages=[wheel_path],
        resource_name=args.resource_name,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
