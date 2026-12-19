param(
    [ValidateSet("docker", "local")]
    [string]$Mode = "local"
)

if ($Mode -eq "docker") {
    Write-Host "=== Building Docker image ===" -ForegroundColor Cyan
    docker build -t zomato-platform:partE .
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "=== Running container on http://localhost:8000 ===" -ForegroundColor Cyan
    docker run --rm -p 8000:8000 zomato-platform:partE
}
else {
    $env:HF_HUB_OFFLINE = "1"
    $env:TRANSFORMERS_OFFLINE = "1"
    $env:PYTHONPATH = "."

    Write-Host "=== Running Uvicorn locally on http://localhost:8000 ===" -ForegroundColor Cyan
    uvicorn app.main:app --host 0.0.0.0 --port 8000
}