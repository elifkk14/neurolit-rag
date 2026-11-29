"""Record every evaluation run in MLflow, so results are kept and comparable over time.

Before this, each run overwrote eval/results.json and the previous numbers were gone.
MLflow keeps one "run" per evaluation with:
  params   the settings that produced it (search mode, model, prompt version, ...)
  metrics  the numbers it produced (Recall@5, refusal rate, tokens per question, ...)
  tags     where it came from (git commit)
  artifact the full JSON report, question by question

Runs are stored locally in ./mlruns (not in git). To browse and compare them:
  pip install mlflow && mlflow ui --backend-store-uri ./mlruns    # then open http://127.0.0.1:5000

MLflow is a development tool, not a server dependency: if it is not installed, evaluation
still runs and only the tracking is skipped.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

from app.answer import SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = "neurolit-eval"


def prompt_version(prompt: str = SYSTEM_PROMPT) -> str:
    """The system prompt is a setting like any other: a changed prompt gets a new version id."""
    return hashlib.sha256(prompt.encode()).hexdigest()[:8]


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
        )
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
        return out.stdout.strip() + ("+uncommitted" if dirty.stdout.strip() else "")
    except OSError:
        return "unknown"


def metric_name(name: str) -> str:
    """MLflow metric names allow letters, digits and _ - . / space: "recall@5" -> "recall_at_5"."""
    return re.sub(r"[^\w\-. /]", "_", name.replace("@", "_at_"))


def log_run(run_name: str, params: dict, metrics: dict, report: dict | None = None) -> str | None:
    """Log one evaluation run. Returns the MLflow run id, or None if MLflow is not installed."""
    try:
        import mlflow
    except ImportError:
        print("(MLflow not installed: run not tracked. pip install mlflow-skinny)")
        return None

    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({k: v for k, v in params.items() if v is not None})
        mlflow.log_metrics({metric_name(k): float(v) for k, v in metrics.items() if v is not None})
        mlflow.set_tag("git_commit", git_commit())
        if report is not None:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / f"{run_name}.json"
                path.write_text(json.dumps(report, indent=2))
                mlflow.log_artifact(str(path))
        print(f"(MLflow run {run.info.run_id[:8]} logged to ./mlruns, experiment {EXPERIMENT!r})")
        return run.info.run_id
