<#
.SYNOPSIS
  Orchestrates a 4x (4-GPU RTX 4090) = 16-GPU Vast.ai fleet to build the 1,500-photo S3 Hunyuan3D-2 cache
  (`s3://img2cad-hy3d-cache-211125529762/img2cad-hy3d-1500/`).
  Labels instances `s3cache_host_0..3` so unrelated Vast.ai instances are never touched.

.EXAMPLE
  .\vast\run_s3_precache_4x4.ps1 -DryRun
  .\vast\run_s3_precache_4x4.ps1
#>
param(
    [int]$NumHosts = 4,
    [int]$GpusPerHost = 4,
    [string]$GpuName = "RTX_4090",
    [string]$AwsProfile = "img2cad-vast",
    [string]$S3Bucket = "img2cad-hy3d-cache-211125529762",
    [string]$S3Prefix = "img2cad-hy3d-1500",
    [string]$ExtraArgs = "",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$vast = "d:\proj\RL\.venv\Scripts\vastai.exe"
$sshKey = "$env:USERPROFILE\.ssh\id_ed25519_vast"
$totalShards = $NumHosts * $GpusPerHost

Write-Host "Searching verified non-CN ${GpusPerHost}x ${GpuName} Vast.ai offers for ${totalShards} parallel shards ..."
$query = "gpu_name=$GpuName num_gpus=$GpusPerHost rentable=true verified=true disk_space>=160 cpu_ram>=110 reliability>=0.985 inet_down>=600"
$offers = (& $vast search offers $query -o "dph" --raw | ConvertFrom-Json) |
    Where-Object { $_.geolocation -notmatch ", CN$" } |
    Select-Object -First $NumHosts

if ($offers.Count -lt $NumHosts) {
    throw "Found only $($offers.Count) matching ${GpusPerHost}x ${GpuName} offers (needed $NumHosts)."
}

$totalDph = ($offers | Measure-Object -Property dph_total -Sum).Sum
$offers | Select-Object id, num_gpus, @{N='dph_total';E={[math]::Round($_.dph_total,3)}}, @{N='per_gpu';E={[math]::Round($_.dph_total/$GpusPerHost,3)}}, cpu_ram, inet_down, geolocation | Format-Table -AutoSize
Write-Host ("Selected {0}x ({1}-GPU {2}) = {3} GPUs | Aggregate burn: `${4:N2}/hr (~`${4:N2} for ~1 hr build)" -f $NumHosts, $GpusPerHost, $GpuName, $totalShards, $totalDph)

if ($DryRun) {
    Write-Host "[DryRun] Exiting without renting instances."
    exit 0
}

$rentedIds = @()
for ($h = 0; $h -lt $NumHosts; $h++) {
    $offerId = $offers[$h].id
    $label = "s3cache_host_$h"
    $res = (& $vast create instance $offerId --image vastai/pytorch:cuda-13.0.2-auto --disk 160 --label $label --ssh --direct --raw | ConvertFrom-Json)
    if (-not $res.success) {
        throw "Failed to rent offer $offerId for $label"
    }
    $cid = $res.new_contract
    $rentedIds += [PSCustomObject]@{ HostIdx = $h; InstanceId = $cid; Label = $label }
    Write-Host "[Rented] $label -> Instance #$cid (Offer $offerId)"
}

Write-Host "Waiting for all $NumHosts instances to reach 'running' state ..."
$readyMap = @{}
$deadline = (Get-Date).AddMinutes(8)
while ($readyMap.Count -lt $NumHosts -and (Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 15
    foreach ($item in $rentedIds) {
        if ($readyMap.ContainsKey($item.HostIdx)) { continue }
        $inst = (& $vast show instance $item.InstanceId --raw | ConvertFrom-Json)
        if ($inst.actual_status -eq "running") {
            $hostAddr = $inst.public_ipaddr
            $portAddr = if ($inst.ports -and $inst.ports.'22/tcp') { $inst.ports.'22/tcp'[0].HostPort } else { $null }
            if (-not $portAddr) {
                $hostAddr = $inst.ssh_host
                $portAddr = $inst.ssh_port
            }
            ssh -i $sshKey -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -o ConnectTimeout=6 -p $portAddr "root@$hostAddr" "echo READY" 2>$null | Out-Null
            if ($LASTEXITCODE -ne 0) {
                $hostAddr = $inst.ssh_host
                $portAddr = $inst.ssh_port
            }
            $readyMap[$item.HostIdx] = [PSCustomObject]@{
                HostIdx    = $item.HostIdx
                InstanceId = $item.InstanceId
                SshHost    = $hostAddr
                SshPort    = $portAddr
            }
            Write-Host "[Running] Host $($item.HostIdx) (#$($item.InstanceId)) SSH ready at ${hostAddr}:${portAddr}"
        }
    }
}

foreach ($h in $readyMap.Keys) {
    $node = $readyMap[$h]
    scp -i $sshKey -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -P $node.SshPort `
        "d:\proj\RL\vast\run_4x_host_worker.sh" "root@$($node.SshHost):/workspace/run_4x_host_worker.sh"
    ssh -i $sshKey -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -p $node.SshPort "root@$($node.SshHost)" `
        "sed -i 's/\r$//' /workspace/run_4x_host_worker.sh && chmod +x /workspace/run_4x_host_worker.sh"

    $cmd = "bash /workspace/run_4x_host_worker.sh $h $GpusPerHost $totalShards '$ExtraArgs'"
    & "d:\proj\RL\vast\launch_s3_worker.ps1" `
        -SshHost $node.SshHost `
        -SshPort $node.SshPort `
        -AwsProfile $AwsProfile `
        -S3Bucket $S3Bucket `
        -S3Prefix $S3Prefix `
        -TmuxSession "s3host_$h" `
        -RemoteCommand $cmd
}

Write-Host "`nAll $($readyMap.Count) x ${GpusPerHost}-GPU hosts launched (${totalShards} parallel GPU shards)!"
Write-Host "Monitor live S3 completion count anytime with:"
Write-Host "  d:\proj\RL\.venv\Scripts\python.exe -m blender_env.s3_cache status --profile $AwsProfile"
