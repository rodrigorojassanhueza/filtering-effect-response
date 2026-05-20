# Equivalente PowerShell.

if (-not (Get-Command pytest -ErrorAction SilentlyContinue)) {
    exit 0
}

$output = pytest -q --no-header 2>&1
$lastLines = $output | Select-Object -Last 5
$lastLines | Write-Output

if ($LASTEXITCODE -ne 0) {
    Write-Error "WARNING: tests failed after edit"
    exit 2
}

exit 0
