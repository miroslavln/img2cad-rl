param(
    [Parameter(Mandatory = $true)]
    [string]$ImageTag,  # e.g. "docker.io/<your-dockerhub-user>/img2cad-blender-rl:latest" or "ghcr.io/miroslavln/img2cad-rl:vast"

    [switch]$NoPush
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    docker info | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "Docker Desktop daemon is not running. Start Docker Desktop first (or push via .github/workflows/docker-publish.yml)."
    }

    Write-Host "[Docker] Building Vast.ai CUDA 12.4 + Headless Blender 4.2 image: $ImageTag" -ForegroundColor Cyan
    docker build --platform linux/amd64 -f docker/Dockerfile.vast -t $ImageTag .
    if ($LASTEXITCODE -ne 0) { throw "docker build failed." }

    if (-not $NoPush) {
        Write-Host "[Docker] Pushing image to registry: $ImageTag" -ForegroundColor Cyan
        docker push $ImageTag
        if ($LASTEXITCODE -ne 0) { throw "docker push failed (run 'docker login' first)." }
        Write-Host "[Docker] Successfully pushed $ImageTag" -ForegroundColor Green
    }
} finally {
    Pop-Location
}
