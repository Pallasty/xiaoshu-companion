$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
if ([Environment]::OSVersion.Platform -ne 'Win32NT') { exit 1 }
$agents = @(Get-Process | Where-Object { $_.ProcessName -in 'agent-bridge','agent-bridge.real' })
$r = @{}
# Optional samples fail independently. Never serialize raw CIM records or error text.
try {
    $load = Get-CimInstance Win32_Processor -Property LoadPercentage |
        Measure-Object -Property LoadPercentage -Average
    if ($null -ne $load.Average) { $r.cpu_pct = [int]$load.Average }
} catch {}
try {
    $os = Get-CimInstance Win32_OperatingSystem -Property FreePhysicalMemory,TotalVisibleMemorySize,LastBootUpTime
    if ($null -ne $os.FreePhysicalMemory -and $os.TotalVisibleMemorySize -gt 0) {
        $r.memory_mib = @([long]($os.FreePhysicalMemory / 1024), [long]($os.TotalVisibleMemorySize / 1024))
    }
    if ($os.LastBootUpTime) {
        $age = ([DateTime]::UtcNow - $os.LastBootUpTime.ToUniversalTime()).TotalSeconds
        if ($age -ge 0) { $r.uptime_s = [long]$age }
    }
} catch {}
try {
    $disk = [IO.DriveInfo]::new($env:SystemDrive)
    $r.disk_mib = @([long]($disk.AvailableFreeSpace / 1MB), [long]($disk.TotalSize / 1MB))
} catch {}
try {
    $smi = "$env:SystemRoot\System32\nvidia-smi.exe"
    if (!(Test-Path -LiteralPath $smi -PathType Leaf)) {
        $smi = "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
    }
    if (Test-Path -LiteralPath $smi -PathType Leaf) {
        $rows = & $smi '--query-gpu=index,utilization.gpu,memory.free,memory.total' '--format=csv,noheader,nounits' 2>$null
        $g = @()
        if ($LASTEXITCODE -eq 0) {
            foreach ($line in $rows) {
                if ($line -match '^\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*$') {
                    $g += ,@([int]$Matches[1], [int]$Matches[2], [int]$Matches[3], [int]$Matches[4])
                    if ($g.Count -eq 8) { break }
                }
            }
        }
        if ($g.Count) { $r.gpus = $g }
    }
} catch {}
@{host=[Environment]::MachineName; ab_process=($agents.Count -gt 0); resources_v1=$r} |
    ConvertTo-Json -Depth 5 -Compress
