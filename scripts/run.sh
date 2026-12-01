#!/usr/bin/env bash
# Run a generator, table-building or analysis command in the release environment.
set -euo pipefail
PACKAGE_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -n ${GBW_ENV_SCRIPT:-} ]]; then
    set +u
    source "$GBW_ENV_SCRIPT" "$(dirname "$GBW_ENV_SCRIPT")"
    set -euo pipefail
fi
export PYTHONPATH="$PACKAGE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
exec python -B -m generator "$@"
