param(
    [string]$Image = "ghcr.io/miroslavln/img2cad-rl:vast-latest",
    [string]$GpuQuery = "gpu_ram>=23 num_gpus=1 inet_down>1000 reliability>0.99 cuda_max_good>=13.0 verified=true",
    [ValidateSet("cad", "blender")]
    [string]$EnvMode = "cad",
    [string]$ModelId = "Qwen/Qwen2.5-VL-7B-Instruct",
    [int]$SftSteps = 0,
    [int]$MaxSteps = 200,
    [int]$MaxCompletionLength = 640,
    [int]$NumGenerations = 8,
    [int]$NumHfSamples = 256,
    [bool]$UseUnsloth = $true,
    [string]$PushToHubRepo = "",
    [int]$DiskGb = 90,
    [switch]$SearchOnly,
    [int]$OfferId = 0
)

$ErrorActionPreference = "Stop"
$VastExe = ".\.venv\Scripts\vastai.exe"
if (-not (Test-Path $VastExe)) {
    Write-Host "Installing vastai CLI into .venv ..." -ForegroundColor Yellow
    uv pip install --python .\.venv\Scripts\python.exe vastai
}

Write-Host "[Vast.ai] Searching offers matching: $GpuQuery" -ForegroundColor Cyan
& $VastExe search offers $GpuQuery -o "dph+" | Select-Object -First 15

if ($SearchOnly -or $OfferId -le 0) {
    Write-Host "`nPass -OfferId <ID> (and optionally -PushToHubRepo <user/repo>) to rent & auto-start GRPO training." -ForegroundColor Green
    exit 0
}

$UnslothFlag = if ($UseUnsloth) { "1" } else { "0" }
$EnvFlags = "-e ENV_MODE=$EnvMode -e MODEL_ID=$ModelId -e SFT_STEPS=$SftSteps -e MAX_STEPS=$MaxSteps -e MAX_COMPLETION_LENGTH=$MaxCompletionLength -e NUM_GENERATIONS=$NumGenerations -e NUM_HF_SAMPLES=$NumHfSamples -e USE_UNSLOTH=$UnslothFlag"
if ($env:HF_TOKEN) {
    $EnvFlags += " -e HF_TOKEN=$($env:HF_TOKEN)"
}
if ($PushToHubRepo) {
    $EnvFlags += " -e PUSH_TO_HUB_REPO=$PushToHubRepo"
}

Write-Host "[Vast.ai] Launching instance on offer #$OfferId with image $Image ..." -ForegroundColor Cyan
& $VastExe create instance $OfferId `
    --image $Image `
    --disk $DiskGb `
    --ssh `
    --direct `
    --env $EnvFlags `
    --onstart-cmd "tmux new-session -d -s grpo '/workspace/img2cad-rl/vast/onstart_train.sh'"
