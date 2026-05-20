#!/usr/bin/env bash
# Ejecuta pytest silenciosamente. Si falla, alerta al agente con exit 2.

set -euo pipefail

if ! command -v pytest &> /dev/null; then
    exit 0
fi

if ! pytest -q --no-header 2>&1 | tail -5; then
    echo "WARNING: tests failed after edit" >&2
    exit 2
fi

exit 0
