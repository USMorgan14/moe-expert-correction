<#
.SYNOPSIS
Builds llama.cpp with the Vulkan backend (Release, Ninja, MSVC) for the synchronous-correction prototype.

.DESCRIPTION
Needs Visual Studio 2022 Build Tools with the C++ workload and the Vulkan SDK (glslc, headers, loader library).
The source lives at a short path because llama.cpp's tree and build directories run past Windows' 260-character
path limit under deep folders.

.EXAMPLE
.\build-llama.ps1
.\build-llama.ps1 -Targets 'llama-server llama-bench' -Clean
.\build-llama.ps1 -Targets test-backend-ops -Tests    # the GPU kernel tests and timings (test-backend-ops perf)
#>
param(
    [string]$Src = 'E:\llama.cpp-killtests',
    [string]$Build = '',
    [string]$Targets = 'llama-server llama-bench llama-cli',
    [switch]$Clean,
    [switch]$Tests,
    [string]$CMakeArgs = ''   # extra configure options, e.g. '-DGGML_RPC=ON' for llama-server --rpc and ggml-rpc-server
)
$ErrorActionPreference = 'Stop'
if (-not $Build) { $Build = Join-Path $Src 'build-vulkan' }
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path $vswhere)) { throw "Visual Studio Build Tools are not installed" }
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "No Visual Studio install has the C++ x64 tools" }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$sdk = Get-ChildItem 'C:\VulkanSDK' -Directory -ErrorAction SilentlyContinue | Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
if (-not $sdk) { throw "The Vulkan SDK is not installed (no C:\VulkanSDK)" }
if (-not (Test-Path (Join-Path $sdk.FullName 'Bin\glslc.exe'))) { throw "glslc.exe is missing from $($sdk.FullName)" }
Write-Host "Visual Studio: $vs"
Write-Host "Vulkan SDK:    $($sdk.FullName)"
if ($Clean -and (Test-Path $Build)) { Remove-Item -LiteralPath $Build -Recurse -Force }

$cores = [Environment]::ProcessorCount
$cfg = "cmake -S `"$Src`" -B `"$Build`" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=$(if ($Tests) { 'ON' } else { 'OFF' }) -DCMAKE_EXE_LINKER_FLAGS=/STACK:16777216 $CMakeArgs"
# a 16 MB main-thread stack: Windows' default 1 MB overflowed (0xC00000FD) loading Qwen4 with --rpc (5 Dec)
$bld = "cmake --build `"$Build`" --config Release -j $cores --target $Targets"
# vcvars64.bat breaks on PATH entries with stray quotes, so the build starts from a minimal PATH.
$minPath = @("$env:SystemRoot\System32", $env:SystemRoot, "$env:SystemRoot\System32\Wbem", "$env:SystemRoot\System32\WindowsPowerShell\v1.0")
$git = Get-Command git -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if ($git) { $minPath += Split-Path -Path $git.Source -Parent }
$cmd = "set `"PATH=$($minPath -join ';')`" && call `"$vcvars`" >nul && set `"VULKAN_SDK=$($sdk.FullName)`" && set `"PATH=$($sdk.FullName)\Bin;!PATH!`" && $cfg && $bld"
$sw = [Diagnostics.Stopwatch]::StartNew()
& cmd.exe /d /v:on /c $cmd  # /v:on: !PATH! expands after vcvars has run, not when the line is read
if ($LASTEXITCODE -ne 0) { throw "build failed with exit code $LASTEXITCODE" }
Write-Host ("Built {0} in {1:F1} min: {2}" -f $Targets, $sw.Elapsed.TotalMinutes, (Join-Path $Build 'bin'))
