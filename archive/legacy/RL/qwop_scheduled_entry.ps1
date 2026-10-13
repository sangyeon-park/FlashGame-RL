param(
    [Parameter(Mandatory=$true)][string]$Manifest,
    [Parameter(Mandatory=$true)][string]$PythonExecutable
)
$ErrorActionPreference = 'Stop'
$taskManifest = Get-Content -LiteralPath $Manifest -Raw -Encoding utf8 | ConvertFrom-Json
$taskGroup = $taskManifest.group
$taskSource = $taskManifest.jobs[0].source_root
$taskStatusPath = Join-Path $taskGroup 'scheduled_entry.json'
$taskState = [ordered]@{
    state='starting'; task_entry_pid=$PID; started_at=(Get-Date).ToString('o');
    source_root=$taskSource; manifest=$Manifest;
    launch_method='Windows Task Scheduler interactive user; hidden protected Python launcher';
    parent_pid=(Get-CimInstance Win32_Process -Filter "ProcessId=$PID").ParentProcessId
}
function Write-TaskState {
    [System.IO.File]::WriteAllText($taskStatusPath,($taskState|ConvertTo-Json -Depth 6),[System.Text.UTF8Encoding]::new($false))
}
try {
    Write-TaskState
    $taskProcess=Start-Process -FilePath $PythonExecutable -ArgumentList @('-u','-m','RL.qwop_study_launch','--manifest',('"'+$Manifest+'"')) `
        -WorkingDirectory $taskSource -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $taskGroup 'launcher.stdout.log') `
        -RedirectStandardError (Join-Path $taskGroup 'launcher.stderr.log')
    # Retain the native process handle before waiting so ExitCode remains available.
    $taskProcessHandle=$taskProcess.Handle
    $taskState.launcher_pid=$taskProcess.Id; $taskState.state='running'; Write-TaskState
    $taskProcess.WaitForExit(); $taskProcess.Refresh()
    $taskExitCode=$taskProcess.ExitCode
    $taskState.exit_code_source='process_handle'
    if ($null -eq $taskExitCode) {
        # Some PowerShell hosts lose ExitCode despite a retained handle. Use only
        # the matching supervisor's terminal record, never infer success.
        $taskLaunchState=Get-Content -LiteralPath (Join-Path $taskGroup 'launch_status.json') -Raw -Encoding utf8 | ConvertFrom-Json
        if ($taskLaunchState.launcher_pid -ne $taskProcess.Id -or
            $taskLaunchState.state -notin @('completed','failed') -or
            $null -eq $taskLaunchState.exit_code) {
            throw 'Launcher ended without a verifiable exit code'
        }
        $taskExitCode=[int]$taskLaunchState.exit_code
        $taskState.exit_code_source='matching_launcher_terminal_record'
    }
    $taskState.exit_code=$taskExitCode
    $taskState.state=if($taskExitCode -eq 0){'completed'}else{'failed'}
    $taskState.finished_at=(Get-Date).ToString('o'); Write-TaskState
    exit $taskExitCode
} catch {
    $taskState.state='failed';$taskState.error=$_.Exception.Message
    $taskState.finished_at=(Get-Date).ToString('o'); Write-TaskState
    throw
}
