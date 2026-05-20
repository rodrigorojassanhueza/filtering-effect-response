#!/usr/bin/env python3
import subprocess
import datetime
import os

def run_command(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "N/A"

def generate_state():
    date_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    python_version = "3.13.9"
    
    branch = run_command("git rev-parse --abbrev-ref HEAD")
    head_commit = run_command("git log -1 --format='%H'")
    recent_commits = run_command("git log -3 --oneline")
    
    tests_discovered = run_command("pytest --collect-only -q")
    
    try:
        with open("docs/agent/SESSION_LOG.md", "r", encoding="utf-8") as f:
            lines = f.readlines()
            last_entry = ""
            for line in reversed(lines):
                if line.startswith("## "):
                    last_entry = line.strip()
                    break
    except Exception:
        last_entry = "N/A"

    state_content = f"""# Estado del Proyecto
*Generado automáticamente por scripts/agent_state.py*

- **Fecha**: {date_str}
- **Python**: {python_version}
- **Branch**: {branch}
- **HEAD**: {head_commit}

## Últimos 3 Commits
```text
{recent_commits}
```

## Última Sesión
{last_entry}

## Tests Descubiertos
```text
{tests_discovered}
```
"""
    with open("docs/agent/PROJECT_STATE.md", "w", encoding="utf-8") as f:
        f.write(state_content)
    print("PROJECT_STATE.md regenerado con éxito.")

if __name__ == "__main__":
    generate_state()
