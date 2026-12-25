"""Offline bundle exporter packaging validated JSON artifacts into a static ES module."""

import hashlib
import json
from pathlib import Path
from typing import Any

from research_core.config import DASHBOARD_ARTIFACTS_DIR, PROJECT_ROOT
from research_core.schemas import (
    validate_forecasts_artifact,
    validate_metadata_artifact,
    validate_metrics_artifact,
    validate_simulation_artifact,
)

DASHBOARD_JS_BUNDLE_PATH: Path = PROJECT_ROOT / "dashboard" / "js" / "artifacts.js"


def export_dashboard_bundle(
    *,
    artifacts_dir: Path = DASHBOARD_ARTIFACTS_DIR,
    output_path: Path = DASHBOARD_JS_BUNDLE_PATH,
) -> dict[str, Any]:
    """Read, re-validate, and bundle all 4 static JSON artifacts into dashboard/js/artifacts.js."""
    files_and_validators = (
        ("metadata", artifacts_dir / "metadata.json", validate_metadata_artifact),
        ("metrics", artifacts_dir / "metrics.json", validate_metrics_artifact),
        ("forecasts", artifacts_dir / "forecasts.json", validate_forecasts_artifact),
        ("simulation", artifacts_dir / "simulation.json", validate_simulation_artifact),
    )

    bundle: dict[str, Any] = {}
    for key, src_path, validator in files_and_validators:
        if not src_path.exists():
            raise FileNotFoundError(
                f"Required dashboard artifact missing: '{src_path}'. Run Phases 3 & 4 first."
            )
        payload = json.loads(src_path.read_text(encoding="utf-8"))
        validator(payload)
        bundle[key] = payload

    serialized = json.dumps(bundle, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    js_content = (
        "// Auto-generated static artifact bundle (zero runtime fetch)\n"
        f"export const ARTIFACTS = Object.freeze({serialized});\n"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(js_content, encoding="utf-8")

    sha256_hex = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return {
        "output_path": str(output_path),
        "bytes": int(output_path.stat().st_size),
        "sha256": sha256_hex,
    }


def main() -> int:
    """CLI entrypoint for offline dashboard JS bundle generation."""
    info = export_dashboard_bundle()
    print(
        f"Dashboard bundle exported | bytes={info['bytes']} | sha256={info['sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
