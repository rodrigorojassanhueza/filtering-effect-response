#!/usr/bin/env bash
# Falla con exit code 2 si el agente intenta editar una ruta prohibida.
# Lee docs/agent/do_not_touch.txt (un patrón glob por línea).

set -euo pipefail

DO_NOT_TOUCH="docs/agent/do_not_touch.txt"

if [ ! -f "$DO_NOT_TOUCH" ]; then
    exit 0  # si no existe el archivo, no bloquea
fi

# Lee paths candidatos desde stdin (Claude Code pasa el path del archivo
# que el agente quiere editar en CLAUDE_FILE_PATHS o stdin).
candidate_paths="${CLAUDE_FILE_PATHS:-$(cat)}"

while IFS= read -r pattern; do
    # ignora líneas vacías o comentarios
    [[ -z "$pattern" || "$pattern" =~ ^# ]] && continue

    for path in $candidate_paths; do
        if [[ "$path" == $pattern ]]; then
            echo "BLOCKED: $path matches forbidden pattern $pattern" >&2
            exit 2
        fi
    done
done < "$DO_NOT_TOUCH"

exit 0
