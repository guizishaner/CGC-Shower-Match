"""Record analytic table lookups before changing production files."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

from fixtures import ROOT
from fixtures import configuration
from fixtures import lookup_snapshot
from fixtures import table_bundle
from fixtures import temporary_directory


def main():
    destination = ROOT / "tests" / "python_baseline.json"
    if destination.exists():
        raise FileExistsError("Preserve the pre-cleanup recording; do not overwrite it")
    with temporary_directory() as folder:
        config = configuration()
        table_bundle(folder, config)
        result = {
            "description": "Synthetic analytic tables; not a production physics or native executable baseline",
            "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "python": sys.version,
            "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in sorted((ROOT / "generator").rglob("*.py"))},
            "lookups": lookup_snapshot(Path(folder), config),
        }
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
