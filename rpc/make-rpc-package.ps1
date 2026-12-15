<#
.SYNOPSIS
Collects ggml-rpc-server, its DLLs, the MSVC runtime and start-rpc-server.ps1 into one folder to copy to a second PC.

.DESCRIPTION
Build first with RPC on, from the same source as the main PC's llama-server (both ends must be the same llama.cpp):
    .\build-llama.ps1 -Src E:\llama.cpp-qwen4 -Build E:\llama.cpp-qwen4\build-vulkan-rpc -Targets 'llama-server ggml-rpc-server' -CMakeArgs '-DGGML_RPC=ON'
The build is Vulkan, so the second PC needs only its normal GPU driver (NVIDIA, AMD or Intel), and AVX2.

.EXAMPLE
.\rpc\make-rpc-package.ps1 -Bin E:\llama.cpp-qwen4\build-vulkan-rpc\bin -Out E:\kt-rpc-package
#>
param(
    [string]$Bin = 'E:\llama.cpp-qwen4\build-vulkan-rpc\bin',
    [string]$Out = 'E:\kt-rpc-package'
)
$ErrorActionPreference = 'Stop'
$files = 'ggml-rpc-server.exe', 'ggml.dll', 'ggml-base.dll', 'ggml-cpu.dll', 'ggml-rpc.dll', 'ggml-vulkan.dll'
foreach ($f in $files) { if (-not (Test-Path (Join-Path $Bin $f))) { throw "Not found: $(Join-Path $Bin $f) (build with -CMakeArgs '-DGGML_RPC=ON')" } }
New-Item -ItemType Directory -Force $Out | Out-Null
foreach ($f in $files) { Copy-Item (Join-Path $Bin $f) $Out -Force }
# the MSVC runtime beside the exe, in case the second PC lacks the Visual C++ redistributable (vcomp140: OpenMP)
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products * -property installationPath
$rt = Get-ChildItem (Join-Path $vs 'VC\Redist\MSVC') -Recurse -Include msvcp140.dll, vcruntime140.dll, vcruntime140_1.dll, vcomp140.dll |
    Where-Object { $_.FullName -match '\\x64\\' -and $_.FullName -notmatch 'debug|onecore' }
foreach ($f in $rt) { Copy-Item $f.FullName $Out -Force }
Copy-Item (Join-Path $PSScriptRoot 'start-rpc-server.ps1') $Out -Force
Get-ChildItem $Out | Select-Object Name, @{ n = 'MB'; e = { [math]::Round($_.Length / 1MB, 1) } } | Format-Table -AutoSize
Write-Host "Copy $Out to the second PC and run start-rpc-server.ps1 there (see its help)"
