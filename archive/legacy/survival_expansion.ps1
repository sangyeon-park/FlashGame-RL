param(
    [ValidateSet('start', 'resume', 'status', 'stop')]
    [string]$Command = 'status',
    [string]$Python = 'C:\Users\tkddu\miniconda3\envs\walk-the-stork\python.exe',
    [string]$SourceProgress = '',
    [int]$Cycles = 0
)

$ErrorActionPreference = 'Stop'
$controller = Join-Path $PSScriptRoot 'unattended_survival_expansion.py'
$controlDirectory = Join-Path $PSScriptRoot 'measurements\infinite_survival\unattended'

if ($Command -eq 'status' -or $Command -eq 'stop') {
    & $Python $controller $Command
    exit $LASTEXITCODE
}
if ($Cycles -lt 0) { throw '-Cycles must be zero (unlimited) or positive.' }
New-Item -ItemType Directory -Path $controlDirectory -Force | Out-Null
# Serialize launches; the worker also holds an OS lock throughout its lifetime.
$launchLock = [System.IO.File]::Open(
    (Join-Path $controlDirectory 'launch.lock'),
    [System.IO.FileMode]::OpenOrCreate, [System.IO.FileAccess]::ReadWrite,
    [System.IO.FileShare]::None)
try {
    $existing = Get-CimInstance Win32_Process -Filter "name='python.exe' OR name='pythonw.exe'" |
        Where-Object {
            $_.CommandLine -like '*run_certified_cycle_expansion.py*' -or
            $_.CommandLine -like '*unattended_survival_expansion.py* worker *'
        }
    if ($existing) {
        throw ('An expansion worker is already running. PID: ' +
            (($existing | Select-Object -ExpandProperty ProcessId) -join ', '))
    }
    $prepareArguments = @($controller, 'prepare')
    if ($SourceProgress) { $prepareArguments += @('--source-progress', $SourceProgress) }
    if ($Cycles -gt 0) { $prepareArguments += @('--cycles', [string]$Cycles) }
    $preparedJson = & $Python @prepareArguments
    if ($LASTEXITCODE -ne 0) { throw 'Could not prepare a verified resume point.' }
    $prepared = ($preparedJson -join "`n") | ConvertFrom-Json
    $runDirectory = $prepared.run_directory
    $arguments = @('-u', ('"{0}"' -f $controller), 'worker',
        '--run-directory', ('"{0}"' -f $runDirectory))
    $process = Start-Process -FilePath $Python -ArgumentList $arguments `
        -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $runDirectory 'stdout.log') `
        -RedirectStandardError (Join-Path $runDirectory 'stderr.log')
    $workerPath = Join-Path $runDirectory 'worker.json'
    $ready = $false
    for ($attempt = 0; $attempt -lt 50; $attempt++) {
        $process.Refresh()
        if ($process.HasExited) {
            throw ('Worker exited during startup. See ' + (Join-Path $runDirectory 'stderr.log'))
        }
        if (Test-Path -LiteralPath $workerPath) {
            $metadata = Get-Content -LiteralPath $workerPath -Raw | ConvertFrom-Json
            if ($metadata.pid -eq $process.Id -and $metadata.status -eq 'running') {
                $ready = $true
                break
            }
        }
        Start-Sleep -Milliseconds 200
    }
    if (-not $ready) { throw ('Worker startup unconfirmed. Run directory: ' + $runDirectory) }
    & $Python $controller status
    if ($LASTEXITCODE -ne 0) { throw 'Worker started but status retrieval failed.' }
}
finally { $launchLock.Dispose() }
