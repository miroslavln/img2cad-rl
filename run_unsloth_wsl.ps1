<#
.SYNOPSIS
Launch Unsloth + vLLM QLoRA GRPO Image-to-CAD training inside WSL2 Ubuntu-22.04.
Forwards any extra CLI arguments directly to `train_grpo.py --unsloth`.

.EXAMPLE
.\run_unsloth_wsl.ps1 --synthetic-only --validate-pipeline
.\run_unsloth_wsl.ps1 --num-generations 4 --max-steps 30
#>

$escapedArgs = ($args | ForEach-Object { "'$_'" }) -join " "
$cmd = "cd /mnt/d/proj/RL && UNSLOTH_VLLM_STANDBY=1 ~/.venvs/img2cad-unsloth/bin/python -u train_grpo.py --unsloth $escapedArgs"
wsl -d Ubuntu-22.04 -- bash -lc $cmd
exit $LASTEXITCODE
