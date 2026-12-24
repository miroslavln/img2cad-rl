param(
    [string]$Distro = "Ubuntu-22.04",
    [string]$TargetDir = "~/proj/img2cad-rl"
)

$ErrorActionPreference = "Stop"
wsl -d $Distro -- bash -lc "mkdir -p $TargetDir && rsync -av --exclude '.venv' --exclude 'outputs' --exclude '__pycache__' /mnt/d/proj/RL/ $TargetDir/"
Write-Host "Synced d:\proj\RL -> WSL ($Distro):$TargetDir" -ForegroundColor Green
