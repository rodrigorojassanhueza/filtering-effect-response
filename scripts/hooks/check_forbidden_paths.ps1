# Equivalente PowerShell para Windows.
# Falla con exit code 2 si el agente intenta editar una ruta prohibida.

$DoNotTouchFile = "docs/agent/do_not_touch.txt"

if (-not (Test-Path $DoNotTouchFile)) {
    exit 0
}

$patterns = Get-Content $DoNotTouchFile | Where-Object {
    $_ -notmatch "^\s*#" -and $_ -notmatch "^\s*$"
}

$candidatePaths = if ($env:CLAUDE_FILE_PATHS) {
    $env:CLAUDE_FILE_PATHS -split "`n"
} else {
    $input
}

foreach ($pattern in $patterns) {
    foreach ($path in $candidatePaths) {
        if ($path -like $pattern) {
            Write-Error "BLOCKED: $path matches forbidden pattern $pattern"
            exit 2
        }
    }
}

exit 0
