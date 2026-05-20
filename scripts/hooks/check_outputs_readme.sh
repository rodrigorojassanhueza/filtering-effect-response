#!/usr/bin/env bash
# Verifica que toda carpeta nueva en outputs/ tenga README.md.
# Compara contra HEAD para detectar carpetas nuevas.

set -euo pipefail

new_dirs=$(git status --porcelain outputs/ 2>/dev/null \
    | awk '/^\?\?/ {print $2}' \
    | xargs -I {} dirname {} \
    | sort -u || true)

missing_readme=0
for d in $new_dirs; do
    if [[ "$d" == outputs/* ]] && [ ! -f "$d/README.md" ]; then
        echo "WARNING: $d carece de README.md (ver docs/agent/outputs_template.md)" >&2
        missing_readme=1
    fi
done

exit 0  # solo advierte, no bloquea
