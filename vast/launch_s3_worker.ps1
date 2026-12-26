<#
.SYNOPSIS
  Securely injects bucket-scoped `img2cad-vast` S3 credentials into a Vast.ai instance over SSH stdin
  (without writing secrets to the repo, Docker image, or remote `ps aux` command line) and optionally
  starts a detached `tmux` command (such as `scripts/precache_dataset_s3.py` or `32B` training).

.EXAMPLE
  .\vast\launch_s3_worker.ps1 -SshHost 192.234.50.233 -SshPort 8189 -VerifyOnly
  .\vast\launch_s3_worker.ps1 -SshHost 192.234.50.233 -SshPort 8189 -TmuxSession s3prep0 `
      -RemoteCommand "cd /workspace/img2cad-rl && /venv/main/bin/python scripts/precache_dataset_s3.py --shard-id 0 --num-shards 4 --pack-shard"
#>
param(
    [Parameter(Mandatory = $true)][string]$SshHost,
    [Parameter(Mandatory = $true)][int]$SshPort,
    [string]$AwsProfile = "img2cad-vast",
    [string]$S3Bucket = "img2cad-hy3d-cache-211125529762",
    [string]$S3Prefix = "img2cad-hy3d-1500",
    [string]$AwsRegion = "us-east-1",
    [string]$SshKey = "$env:USERPROFILE\.ssh\id_ed25519_vast",
    [string]$TmuxSession = "s3worker",
    [string]$RemoteCommand = "",
    [switch]$VerifyOnly
)

$ErrorActionPreference = "Stop"

$ak = (aws configure get aws_access_key_id --profile $AwsProfile).Trim()
$sk = (aws configure get aws_secret_access_key --profile $AwsProfile).Trim()
if (-not $ak -or -not $sk) {
    throw "Could not read credentials from local AWS profile '$AwsProfile'."
}

# Stream 0600 env file over SSH stdin so secrets never appear in `ps aux` or shell history
$envPayload = @"
umask 077
cat > /root/.img2cad_s3_env << 'ENVEOF'
export AWS_ACCESS_KEY_ID='$ak'
export AWS_SECRET_ACCESS_KEY='$sk'
export AWS_DEFAULT_REGION='$AwsRegion'
export IMG2CAD_S3_BUCKET='$S3Bucket'
export IMG2CAD_S3_PREFIX='$S3Prefix'
ENVEOF
chmod 600 /root/.img2cad_s3_env
"@

$envPayload -replace "`r", "" | ssh -i $SshKey -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -p $SshPort "root@$SshHost" "bash -s"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to provision /root/.img2cad_s3_env on root@${SshHost}:${SshPort}"
}
Write-Host "[S3 Env] Provisioned /root/.img2cad_s3_env (0600) on root@${SshHost}:${SshPort} (KeyId=$ak, Bucket=$S3Bucket)"

if ($VerifyOnly -or -not $RemoteCommand) {
    $verifyScript = @'
set -e
source /root/.img2cad_s3_env
PYBIN=$( [ -x /venv/main/bin/python ] && echo /venv/main/bin/python || which python3 )
$PYBIN -c "import os, boto3; s3=boto3.client('s3'); b=os.environ['IMG2CAD_S3_BUCKET']; r=s3.list_objects_v2(Bucket=b, MaxKeys=5); print('REMOTE_S3_OK:', b, 'keys=', [x['Key'] for x in r.get('Contents', [])])"
'@
    $verifyScript -replace "`r", "" | ssh -i $SshKey -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -p $SshPort "root@$SshHost" "bash -s"
    exit $LASTEXITCODE
}

$launchScript = @"
set -e
command -v tmux >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq tmux)
tmux kill-session -t $TmuxSession 2>/dev/null || true
tmux new-session -d -s $TmuxSession "source /root/.img2cad_s3_env && $RemoteCommand"
tmux ls
echo "LAUNCHED_TMUX:$TmuxSession"
"@

$launchScript -replace "`r", "" | ssh -i $SshKey -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -p $SshPort "root@$SshHost" "bash -s"
