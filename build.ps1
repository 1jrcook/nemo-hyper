param(
    [ValidateSet("all", "engine", "pack", "test")]
    [string]$Target = "all"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$bin  = Join-Path $root "build"
New-Item -ItemType Directory -Force -Path $bin | Out-Null

$vcvarsCandidates = @(
    "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsarm64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsarm64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvarsarm64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvarsarm64.bat"
)
$vcvars = $vcvarsCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $vcvars) {
    throw "Visual Studio 2022 ARM64 Build Tools (vcvarsarm64.bat) not found."
}

$clangCandidates = @(
    $env:CLANGXX,
    "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\Llvm\ARM64\bin\clang++.exe",
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\Llvm\ARM64\bin\clang++.exe",
    "C:\Program Files\LLVM\bin\clang++.exe"
) | Where-Object { $_ }
$clang = $clangCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $clang) {
    $cmd = Get-Command clang++.exe -ErrorAction SilentlyContinue
    if ($cmd) { $clang = $cmd.Source }
}
if (-not $clang) {
    throw "clang++.exe (Windows ARM64) not found. Install LLVM ARM64 or VS Build Tools Clang."
}

$flags = "-O3 -std=c++20 -march=armv8.7-a+dotprod+i8mm+fp16+bf16 -fno-math-errno -DNDEBUG -D_CRT_SECURE_NO_WARNINGS"

if ($Target -eq "pack" -or $Target -eq "all") {
    Write-Host "Building nemo-pack.exe with $clang ..."
    cmd /c "`"$vcvars`" >nul && `"$clang`" $flags `"$root\src\nemo_pack.cpp`" -o `"$bin\nemo-pack.exe`" -lsynchronization"
    if ($LASTEXITCODE -ne 0) { throw "nemo-pack build failed" }
    Write-Host "Built nemo-pack.exe ($((Get-Item "$bin\nemo-pack.exe").Length) bytes)"
}

if ($Target -eq "engine" -or $Target -eq "all") {
    Write-Host "Building nemo-hyper.exe with $clang ..."
    cmd /c "`"$vcvars`" >nul && `"$clang`" $flags `"$root\src\main.cpp`" -o `"$bin\nemo-hyper.exe`" -lws2_32 -lsynchronization"
    if ($LASTEXITCODE -ne 0) { throw "nemo-hyper build failed" }
    Write-Host "Built nemo-hyper.exe ($((Get-Item "$bin\nemo-hyper.exe").Length) bytes)"
}

if ($Target -eq "test" -or $Target -eq "all") {
    Write-Host "Building test_v3_units.exe with $clang ..."
    cmd /c "`"$vcvars`" >nul && `"$clang`" $flags -I`"$root\src`" `"$root\tests\test_v3_units.cpp`" -o `"$bin\test_v3_units.exe`" -lws2_32 -lsynchronization"
    if ($LASTEXITCODE -ne 0) { throw "test_v3_units build failed" }
    Write-Host "Running test_v3_units.exe ..."
    & "$bin\test_v3_units.exe"
    if ($LASTEXITCODE -ne 0) { throw "unit tests failed" }
}
