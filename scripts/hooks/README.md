# Hooks de enforcement

Estos scripts se invocan desde `.claude/settings.json` (hooks de Claude Code)
y pueden adaptarse a Codex CLI vía `[hooks]` en `.codex/config.toml`.

## Variantes POSIX vs PowerShell

- `*.sh`: bash / zsh (Linux, macOS, WSL)
- `*.ps1`: PowerShell (Windows nativo)

Si Rodrigo trabaja en Windows con PowerShell, los hooks de Claude Code
deben invocar las variantes `.ps1`. Editar `.claude/settings.json` para usar:

    "command": "pwsh scripts/hooks/check_forbidden_paths.ps1"

en lugar de `bash scripts/hooks/check_forbidden_paths.sh`.

## Permisos POSIX

Si estás en macOS/Linux, ejecuta una vez:

    chmod +x scripts/hooks/*.sh
