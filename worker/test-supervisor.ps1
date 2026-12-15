<#
.SYNOPSIS
A supervisor-and-worker agent loop: the main PC's model (Qwen4 on the B580, run-kt-server.ps1) plans a task and hands
subtasks to the worker PC's model (start-worker.ps1) through one tool, delegate_to_worker, then reviews the results.

.DESCRIPTION
The supervisor sees the task and the tool. Each tool call it makes is sent to the worker as its own chat (the
worker sees only that subtask and the context the supervisor passes), and the worker's answer goes back to the
supervisor as the tool's result. The loop ends when the supervisor answers without calling the tool, or after
-MaxSteps tool calls. Prints each hand-off with its time and speed, then the final answer.

-WorkerUrl http://127.0.0.1:8080 with no key file points the worker at the supervisor's own server: a dry run of
the loop on one PC.

.EXAMPLE
.\test-supervisor.ps1 -WorkerUrl http://192.168.8.145:8090 -WorkerKeyFile .\worker-key.txt
.\test-supervisor.ps1 -WorkerUrl http://192.168.8.145:8090 -WorkerKeyFile .\worker-key.txt -Task 'Write a Python CLI that ...'
#>
param(
    [Parameter(Mandatory)][string]$WorkerUrl,
    [string]$WorkerKeyFile = '',
    [string]$SupervisorUrl = 'http://127.0.0.1:8080',
    [string]$Task = 'Write a small Python module with two functions: split_csv_line(line), which splits one CSV line and respects double-quoted fields with commas and doubled quotes inside them, and median(values), which returns the median of a non-empty list of numbers. Then write pytest tests covering normal and edge cases for both. Give the final module and the final test file.',
    [int]$MaxSteps = 6,
    [int]$WorkerMaxTokens = 6144,   # a dry run cut the worker off at 2,048 and the supervisor re-asked
    [int]$SupervisorMaxTokens = 12288   # thinking plus the final files: 4,096 cut the final answer short
)
$ErrorActionPreference = 'Stop'
$workerHeaders = @{}
if ($WorkerKeyFile) {
    if (-not (Test-Path $WorkerKeyFile)) { throw "Not found: $WorkerKeyFile (copy worker-key.txt from the worker PC)" }
    $workerHeaders['Authorization'] = 'Bearer ' + (Get-Content $WorkerKeyFile -Raw).Trim()
}

function Invoke-Chat([string]$Url, [hashtable]$Headers, $Body) {
    $json = $Body | ConvertTo-Json -Depth 30 -Compress
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $r = Invoke-RestMethod "$Url/v1/chat/completions" -Method Post -ContentType 'application/json; charset=utf-8' `
        -Headers $Headers -Body ([Text.Encoding]::UTF8.GetBytes($json)) -TimeoutSec 900
    $r | Add-Member wall_s ([math]::Round($sw.Elapsed.TotalSeconds, 1))
    return $r
}

$tool = @{
    type = 'function'
    function = @{
        name = 'delegate_to_worker'
        description = 'Hand one self-contained subtask to the worker model on the second PC and get its answer back. The worker sees only what you put in task and context, not this conversation, so include every requirement, name and piece of code it needs. Use it for drafting code, tests or text; review what comes back.'
        parameters = @{
            type = 'object'
            properties = @{
                task = @{ type = 'string'; description = 'The subtask, with all requirements' }
                context = @{ type = 'string'; description = 'Code or facts the worker needs (optional)' }
            }
            required = @('task')
        }
    }
}
$messages = [System.Collections.ArrayList]@(
    @{ role = 'system'; content = 'You are the supervisor of a two-model team. A worker model on another computer does the drafting: hand it focused subtasks with delegate_to_worker (one subtask per call). Plan first, delegate, then check each result yourself and fix or re-delegate what is wrong. When everything is done and checked, give the final answer yourself without calling the tool.' },
    @{ role = 'user'; content = $Task }
)

Write-Host "Supervisor: $SupervisorUrl   Worker: $WorkerUrl"
$total = [Diagnostics.Stopwatch]::StartNew()
$steps = 0; $supS = 0.0; $wrkS = 0.0
while ($true) {
    $body = @{ messages = $messages; tools = @($tool); max_tokens = $SupervisorMaxTokens; temperature = 0.3 }
    if ($steps -ge $MaxSteps) { $body.Remove('tools'); $messages.Add(@{ role = 'user'; content = 'Stop delegating now and give the final answer.' }) | Out-Null }
    $r = Invoke-Chat $SupervisorUrl @{} $body
    $supS += $r.wall_s
    $m = $r.choices[0].message
    Write-Host ("[supervisor] {0} s, {1} tokens at {2:N1} tok/s" -f $r.wall_s, $r.timings.predicted_n, $r.timings.predicted_per_second) -ForegroundColor Cyan
    if (-not $m.tool_calls) { break }
    $messages.Add(@{ role = 'assistant'; content = "$($m.content)"; tool_calls = @($m.tool_calls) }) | Out-Null
    foreach ($tc in $m.tool_calls) {
        $steps++
        $targs = $tc.function.arguments | ConvertFrom-Json
        $sub = [string]$targs.task
        if ($targs.context) { $sub += "`n`nContext:`n" + [string]$targs.context }
        $short = ($targs.task -replace '\s+', ' '); if ($short.Length -gt 110) { $short = $short.Substring(0, 110) + '...' }
        Write-Host "[hand-off $steps] $short" -ForegroundColor Yellow
        $w = Invoke-Chat $WorkerUrl $workerHeaders @{
            messages = @(@{ role = 'system'; content = 'You are a worker model. Do exactly the subtask you are given and return the result (code in fenced blocks), with no questions back.' },
                         @{ role = 'user'; content = $sub })
            max_tokens = $WorkerMaxTokens; temperature = 0.2
        }
        $wrkS += $w.wall_s
        $out = [string]$w.choices[0].message.content
        Write-Host ("[worker]     {0} s, {1} tokens at {2:N1} tok/s" -f $w.wall_s, $w.timings.predicted_n, $w.timings.predicted_per_second) -ForegroundColor Green
        $messages.Add(@{ role = 'tool'; tool_call_id = $tc.id; content = $out }) | Out-Null
    }
}
Write-Host ''
Write-Host '===== Final answer =====' -ForegroundColor Cyan
Write-Host $m.content
Write-Host ''
Write-Host ("{0} hand-offs; supervisor {1:N0} s, worker {2:N0} s, total {3:N0} s" -f $steps, $supS, $wrkS, $total.Elapsed.TotalSeconds)
