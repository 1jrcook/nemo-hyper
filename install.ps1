<#
.SYNOPSIS
  One-click installer for nemo-hyper (Mistral 5 Nano / NemoChonk-Nano-95B-A7B-Preview)
  specifically engineered for Windows 11 ARM64 Snapdragon X2 Elite laptops.

.EXAMPLE
  irm https://raw.githubusercontent.com/1jrcook/nemo-hyper/main/install.ps1 | iex

.EXAMPLE
  .\install.ps1 -Variant Both -InstallDir "D:\NemoHyper" -KeepRaw:$false
#>
[CmdletBinding()]
param(
    [ValidateSet("", "Stock", "Abliterated", "Both")]
    [string]$Variant = "",
    [string]$InstallDir = "",
    [switch]$SkipVision,
    [switch]$KeepRaw,
    [switch]$NoShortcuts,
    [switch]$NoLaunch,
    [switch]$Force,
    [switch]$DryRun,
    [string]$ReleaseTag = "v4.2.0"
)

$ErrorActionPreference = "Stop"

# --- Constants ---
$RepoSlug        = "1jrcook/nemo-hyper"
$ZipName         = "nemo-hyper-$ReleaseTag-win-arm64.zip"
$ReleaseZipUrl   = "https://github.com/$RepoSlug/releases/download/$ReleaseTag/$ZipName"
$HfBaseUrl       = "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/main"
$AblitUrl        = "https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/resolve/main/abliteration_edit.safetensors"
$AblitSha256     = "29b6c8b38d933396b2500a77ba1e0b3b6dd9c976b20017ec9aa3bc589165466b"
$HfRequiredFiles = @(
    "params.json",
    "tekken.json",
    "consolidated-00001-of-00004.safetensors",
    "consolidated-00002-of-00004.safetensors",
    "consolidated-00003-of-00004.safetensors",
    "consolidated-00004-of-00004.safetensors"
)

function Write-Banner {
    Write-Host ""
    Write-Host "============================================================================" -ForegroundColor Cyan
    Write-Host "  nemo-hyper $ReleaseTag — Mistral 5 Nano (95B-A7B) One-Click Installer" -ForegroundColor Cyan
    Write-Host "  Hardware target: Windows 11 ARM64 · Snapdragon X2 Elite (Extreme)" -ForegroundColor Yellow
    Write-Host "============================================================================" -ForegroundColor Cyan
    Write-Host ""
}

function Write-Step([string]$msg) {
    Write-Host "`n==> $msg" -ForegroundColor Green
}

function Write-Info([string]$msg) {
    Write-Host "    $msg" -ForegroundColor Gray
}

function Write-Warn([string]$msg) {
    Write-Host "    [!] $msg" -ForegroundColor Yellow
}

function Ask-YesNo([string]$prompt, [bool]$defaultYes = $true) {
    $hint = if ($defaultYes) { "[Y/n]" } else { "[y/N]" }
    $ans = Read-Host "$prompt $hint"
    if ([string]::IsNullOrWhiteSpace($ans)) { return $defaultYes }
    return ($ans.Trim().ToLower().StartsWith("y"))
}

function Get-HostArch {
    try {
        return [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString().ToUpper()
    } catch {
        if ($env:PROCESSOR_ARCHITEW6432) { return $env:PROCESSOR_ARCHITEW6432.ToUpper() }
        return "$env:PROCESSOR_ARCHITECTURE".ToUpper()
    }
}

function Download-FileResumable([string]$url, [string]$destPath, [string]$label) {
    Write-Info "Downloading $label ..."
    if ($DryRun) {
        Write-Info "[DryRun] Would download $url -> $destPath"
        return
    }
    $parent = Split-Path -Parent $destPath
    if ($parent -and -not (Test-Path $parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) {
        & $curl.Source -L -C - --retry 5 --retry-delay 3 --fail --progress-bar -o $destPath $url
        if ($LASTEXITCODE -ne 0) {
            throw "Download failed ($LASTEXITCODE) for $url"
        }
    } else {
        $ProgressPreference = "Continue"
        Invoke-WebRequest -Uri $url -OutFile $destPath -UseBasicParsing
    }
}

function Create-DesktopShortcut([string]$shortcutName, [string]$targetPath, [string]$workingDir, [string]$description) {
    try {
        $desktop = [Environment]::GetFolderPath("Desktop")
        if (-not $desktop -or -not (Test-Path $desktop)) { return }
        $lnkPath = Join-Path $desktop "$shortcutName.lnk"
        $wsh = New-Object -ComObject WScript.Shell
        $sc = $wsh.CreateShortcut($lnkPath)
        $sc.TargetPath = $targetPath
        $sc.WorkingDirectory = $workingDir
        $sc.Description = $description
        $sc.Save()
        Write-Info "Created Desktop shortcut: $lnkPath"
    } catch {
        Write-Warn "Could not create Desktop shortcut '$shortcutName': $($_.Exception.Message)"
    }
}

function Write-LauncherCmd {
    param(
        [string]$CmdPath,
        [string]$Title,
        [string]$Alias,
        [string]$ModelArg,
        [int]$Threads,
        [int]$CtxSize,
        [bool]$UseVision,
        [bool]$UseAblit,
        [bool]$UseGpu
    )

    $extra = ""
    if ($UseVision) {
        $extra += ' --mmproj "%ROOT%\models\NemoChonk-Nano-95B.nchv" --vision-max-pixels 2371600 --vision-default-pixels 784000 --vision-idle-s 90'
    }
    if ($UseAblit) {
        $extra += ' --ablit "%ROOT%\models\abliteration_edit.safetensors"'
    }
    $gpuFlag = if ($UseGpu) { "--gpu" } else { "--no-gpu" }

    $lines = @(
        '@echo off',
        'setlocal',
        "title $Title",
        'set "ROOT=%~dp0"',
        'if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"',
        'set "PORT=8080"',
        'echo.',
        "echo ============================================================================",
        "echo   $Title",
        'echo   OpenAI API : http://127.0.0.1:%PORT%/v1',
        'echo   Web Chat UI: "%ROOT%\ui\chat.html"',
        'echo ============================================================================',
        'echo.',
        'start "" powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 240;$i++){try{$r=Invoke-RestMethod http://127.0.0.1:%PORT%/health -TimeoutSec 2;if($r.status -eq ''ok''){Start-Process ''%ROOT%\ui\chat.html'';break}}catch{} Start-Sleep -Milliseconds 500}"',
        "`"%ROOT%\nemo-hyper.exe`" -m `"%ROOT%\models\$ModelArg`" --serve --host 127.0.0.1 --port %PORT% -c $CtxSize -t $Threads --run-in hybrid --alias `"$Alias`" -np 4 --decode-share 0.5 --prefill-chunk 128 --macro-prefill-m 1024 --prefix-cache-mb 512 --ctx-cache-dir `"%ROOT%\cache\nemo-ctx`" --ctx-cache-gb 12 --spec auto --draft-rows 3 --npu --npu-min-m 1 $gpuFlag --npu-dir `"%ROOT%\npu`"$extra",
        'echo.',
        'pause'
    )
    if ($DryRun) {
        Write-Info "[DryRun] Would write launcher: $CmdPath"
    } else {
        [System.IO.File]::WriteAllText($CmdPath, ($lines -join "`r`n") + "`r`n", [System.Text.Encoding]::ASCII)
    }
}

# ============================================================================
# 1. Hardware Pre-Flight Check (Snapdragon X2 Elite / Windows 11 ARM64)
# ============================================================================
Write-Banner
Write-Step "1/6 Checking hardware compatibility"

$osArch = Get-HostArch
$cpuInfo = $null
$ramGB = 0
try { $cpuInfo = Get-CimInstance Win32_Processor | Select-Object -First 1 } catch {}
try {
    $cs = Get-CimInstance Win32_ComputerSystem
    $ramGB = [math]::Round($cs.TotalPhysicalMemory / 1GB, 1)
} catch {}

$cpuName = if ($cpuInfo -and $cpuInfo.Name) { $cpuInfo.Name.Trim() } else { "Unknown CPU" }
$logicalCores = if ($cpuInfo -and $cpuInfo.NumberOfLogicalProcessors) { [int]$cpuInfo.NumberOfLogicalProcessors } else { [Environment]::ProcessorCount }

Write-Info "OS Architecture : $osArch"
Write-Info "Processor       : $cpuName ($logicalCores logical cores)"
Write-Info "System RAM      : $ramGB GB"

if ($osArch -ne "ARM64") {
    Write-Host ""
    Write-Host "ERROR: nemo-hyper is compiled specifically for Windows 11 ARM64" -ForegroundColor Red
    Write-Host "       (ARMv8.7-A I8MM/DOTPROD/BF16 + Qualcomm Hexagon HTP0 NPU)." -ForegroundColor Red
    Write-Host "       Detected architecture: $osArch" -ForegroundColor Red
    if (-not $Force) {
        throw "Unsupported architecture ($osArch). Pass -Force only if testing."
    }
}

if ($cpuName -match "X2\s*Elite") {
    Write-Host "    [OK] Snapdragon X2 Elite detected — exact target silicon!" -ForegroundColor Green
} elseif ($cpuName -match "Snapdragon|Qualcomm") {
    Write-Warn "Qualcomm Snapdragon detected ($cpuName). Tuned primarily for Snapdragon X2 Elite (48 GB); will auto-adapt threads & RAM."
} else {
    Write-Warn "Non-Snapdragon ARM64 CPU detected ($cpuName). Hexagon HTP0 NPU offload will be unavailable; CPU I8MM mode will still work if ARMv8.7-A+I8MM is supported."
}

if ($ramGB -gt 0 -and $ramGB -lt 30) {
    Write-Warn "Detected $ramGB GB RAM. 48 GB is recommended for 30-36 tok/s hot-expert caching; <32 GB will stream more experts from NVMe."
}

# Check VC++ ARM64 runtime for ggml-hexagon.dll
$hasVcrt = (Test-Path "$env:SystemRoot\System32\msvcp140.dll") -and (Test-Path "$env:SystemRoot\System32\vcruntime140.dll")
if (-not $hasVcrt) {
    Write-Warn "Microsoft Visual C++ ARM64 Runtime (msvcp140.dll) not detected — needed for Hexagon HTP0 NPU offload."
    if (-not $DryRun -and (Get-Command winget -ErrorAction SilentlyContinue)) {
        if (Ask-YesNo "    Install Microsoft.VCRedist.2015+.arm64 via winget now?" $true) {
            winget install --exact --id Microsoft.VCRedist.2015+.arm64 --accept-package-agreements --accept-source-agreements
        }
    }
}

# ============================================================================
# 2. Interactive Options (Stock / Abliterated / Both + Vision + Folder)
# ============================================================================
Write-Step "2/6 Choose installation options"

if ([string]::IsNullOrWhiteSpace($Variant)) {
    Write-Host ""
    Write-Host "  Which Mistral 5 Nano (95B-A7B) variant(s) do you want?" -ForegroundColor White
    Write-Host "    [1] Stock        — Official mistralai/NemoChonk-Nano-95B-A7B-Preview" -ForegroundColor Gray
    Write-Host "    [2] Abliterated  — OpenUncensored 1 MB load-time sidecar (0 extra RAM, 0% slowdown)" -ForegroundColor Gray
    Write-Host "    [3] Both         — Share one 52 GB .nch3 model + 1 MB sidecar, separate launchers (Recommended)" -ForegroundColor Cyan
    Write-Host ""
    $pick = Read-Host "  Select [1/2/3] (default 3)"
    switch ($pick.Trim()) {
        "1" { $Variant = "Stock" }
        "2" { $Variant = "Abliterated" }
        default { $Variant = "Both" }
    }
}

$wantStock = ($Variant -eq "Stock" -or $Variant -eq "Both")
$wantAblit = ($Variant -eq "Abliterated" -or $Variant -eq "Both")

if ([string]::IsNullOrWhiteSpace($InstallDir)) {
    $defaultDir = Join-Path $env:USERPROFILE "NemoHyper"
    if ($DryRun) {
        $InstallDir = $defaultDir
    } else {
        $entered = Read-Host "  Install directory (default: $defaultDir)"
        $InstallDir = if ([string]::IsNullOrWhiteSpace($entered)) { $defaultDir } else { $entered.Trim().Trim('"') }
    }
}

$wantVision = -not $SkipVision
if (-not $SkipVision -and -not $DryRun) {
    $wantVision = Ask-YesNo "  Enable native Pixtral Vision (+3.34 GB .nchv packed from same download)?" $true
}

$deleteRawAfter = -not $KeepRaw
if (-not $KeepRaw -and -not $DryRun) {
    $deleteRawAfter = Ask-YesNo "  Delete temporary 63.3 GB Hugging Face raw shards after packing (saves 63 GB SSD)?" $true
}

$makeShortcuts = -not $NoShortcuts
if (-not $NoShortcuts -and -not $DryRun) {
    $makeShortcuts = Ask-YesNo "  Create Desktop shortcuts?" $true
}

# Disk space check
$driveRoot = [System.IO.Path]::GetPathRoot([System.IO.Path]::GetFullPath($InstallDir))
$modelsDir = Join-Path $InstallDir "models"
$nch2Path  = Join-Path $modelsDir "NemoChonk-Nano-95B.nch2"
$nch3Path  = Join-Path $modelsDir "NemoChonk-Nano-95B.nch3"
$nchvPath  = Join-Path $modelsDir "NemoChonk-Nano-95B.nchv"
$hasNch3   = (Test-Path $nch3Path) -and ((Get-Item $nch3Path).Length -gt 48GB)
$hasNch2   = (Test-Path $nch2Path) -and ((Get-Item $nch2Path).Length -gt 50GB)
$alreadyPacked = $hasNch3 -or $hasNch2

try {
    $drv = Get-PSDrive -Name $driveRoot.Substring(0, 1) -ErrorAction SilentlyContinue
    if ($drv) {
        $freeGB = [math]::Round($drv.Free / 1GB, 1)
        $needGB = if ($hasNch3) { 5 } elseif ($hasNch2) { 54 } else { 125 }
        Write-Info "Target drive ($driveRoot): $freeGB GB free (needs ~$needGB GB peak during first-time pack, ~55.4 GB final with Vision)"
        if (-not $alreadyPacked -and $freeGB -lt 122 -and -not $Force -and -not $DryRun) {
            Write-Warn "Less than 122 GB free on $driveRoot! First-time download (63.3 GB) + pack needs ~125 GB temporary space."
            if (-not (Ask-YesNo "    Continue anyway?" $false)) { return }
        }
    }
} catch {}

Write-Host ""
Write-Info "Summary:"
Write-Info "  Variant     : $Variant (Stock=$wantStock, Abliterated=$wantAblit)"
Write-Info "  Vision      : $wantVision"
Write-Info "  Install Dir : $InstallDir"
Write-Info "  Cleanup Raw : $deleteRawAfter"

if (-not $DryRun) {
    New-Item -ItemType Directory -Force -Path $InstallDir, $modelsDir, (Join-Path $InstallDir "cache\nemo-ctx"), (Join-Path $InstallDir "ui") | Out-Null
}

# ============================================================================
# 3. Install nemo-hyper Engine + Hexagon HTP0 NPU Runtime
# ============================================================================
Write-Step "3/6 Installing nemo-hyper $ReleaseTag engine & Hexagon HTP0 NPU runtime"

$scriptDir = if ($PSScriptRoot) { $PSScriptRoot } else { "" }
$localZip  = if ($scriptDir) { Join-Path $scriptDir $ZipName } else { "" }
$zipDest   = Join-Path $InstallDir $ZipName

if ($scriptDir -and (Test-Path (Join-Path $scriptDir "nemo-hyper.exe")) -and (Test-Path (Join-Path $scriptDir "nemo-pack.exe"))) {
    Write-Info "Using local extracted binaries from $scriptDir"
    if (-not $DryRun -and ($scriptDir.TrimEnd('\') -ne $InstallDir.TrimEnd('\'))) {
        Copy-Item (Join-Path $scriptDir "nemo-hyper.exe") $InstallDir -Force
        Copy-Item (Join-Path $scriptDir "nemo-pack.exe")  $InstallDir -Force
        if (Test-Path (Join-Path $scriptDir "npu")) { Copy-Item (Join-Path $scriptDir "npu") $InstallDir -Recurse -Force }
        if (Test-Path (Join-Path $scriptDir "ui"))  { Copy-Item (Join-Path $scriptDir "ui")  $InstallDir -Recurse -Force }
    }
} elseif ($localZip -and (Test-Path $localZip)) {
    Write-Info "Extracting local release archive $localZip ..."
    if (-not $DryRun) { Expand-Archive -Path $localZip -DestinationPath $InstallDir -Force }
} else {
    Download-FileResumable -url $ReleaseZipUrl -destPath $zipDest -label $ZipName
    if (-not $DryRun) {
        Write-Info "Extracting $ZipName ..."
        Expand-Archive -Path $zipDest -DestinationPath $InstallDir -Force
        Remove-Item $zipDest -Force -ErrorAction SilentlyContinue
    }
}

# ============================================================================
# 4. Download Model Weights (Resumable) & OpenUncensored 1 MB Sidecar
# ============================================================================
Write-Step "4/6 Downloading Mistral 5 Nano weights"

$rawDir = Join-Path $InstallDir "raw_hf"
$needVisionPack = $wantVision -and (-not (Test-Path $nchvPath) -or ((Get-Item $nchvPath).Length -lt 3GB))

if ($alreadyPacked -and -not $needVisionPack) {
    $foundPath = if ($hasNch3) { $nch3Path } else { $nch2Path }
    Write-Host "    [OK] Existing packed model found ($foundPath) — skipping 63.3 GB download!" -ForegroundColor Green
} else {
    Write-Info "Source: mistralai/NemoChonk-Nano-95B-A7B-Preview (~63.3 GB, resumable via curl)"
    foreach ($f in $HfRequiredFiles) {
        Download-FileResumable -url "$HfBaseUrl/$f" -destPath (Join-Path $rawDir $f) -label $f
    }
}

$ablitPath = Join-Path $modelsDir "abliteration_edit.safetensors"
if ($wantAblit) {
    Write-Info "Fetching 1.0 MB OpenUncensored abliteration sidecar (zero runtime slowdown) ..."
    $needAblitDl = $true
    if (Test-Path $ablitPath) {
        $existingHash = (Get-FileHash $ablitPath -Algorithm SHA256).Hash.ToLower()
        if ($existingHash -eq $AblitSha256) {
            Write-Host "    [OK] Verified existing abliteration_edit.safetensors (SHA-256 exact match)" -ForegroundColor Green
            $needAblitDl = $false
        }
    }
    if ($needAblitDl) {
        Download-FileResumable -url $AblitUrl -destPath $ablitPath -label "abliteration_edit.safetensors (1.0 MB)"
        if (-not $DryRun) {
            $gotHash = (Get-FileHash $ablitPath -Algorithm SHA256).Hash.ToLower()
            if ($gotHash -ne $AblitSha256) {
                Remove-Item $ablitPath -Force -ErrorAction SilentlyContinue
                throw "SHA-256 mismatch on abliteration_edit.safetensors! Expected $AblitSha256, got $gotHash"
            }
            Write-Host "    [OK] Verified abliteration_edit.safetensors SHA-256 ($gotHash)" -ForegroundColor Green
        }
    }
}

# ============================================================================
# 5. Pack Lossless NCH3 (Compact Dead-Unit Pruned + grp4 Palette MXFP4) & Optional Vision
# ============================================================================
Write-Step "5/6 Packing model for Snapdragon X2 Elite (Lossless NCH3 + optional NCHV)"

$packExe = Join-Path $InstallDir "nemo-pack.exe"
$outPrefix = Join-Path $modelsDir "NemoChonk-Nano-95B"
$freshNch2 = $false

if (-not $alreadyPacked) {
    Write-Info "Running nemo-pack.exe --v2 (native MXFP4 lossless repack, ~2-4 min on NVMe) ..."
    if ($DryRun) {
        Write-Info "[DryRun] Would run: `"$packExe`" --v2 `"$rawDir`" `"$outPrefix`""
    } else {
        & $packExe --v2 $rawDir $outPrefix
        if ($LASTEXITCODE -ne 0) { throw "nemo-pack --v2 failed with exit code $LASTEXITCODE" }
        $freshNch2 = $true
        $hasNch2 = $true
    }
} else {
    Write-Info "Existing packed model found — skipping --v2 repack."
}

if ($needVisionPack) {
    Write-Info "Packing BF16 Pixtral Vision sidecar (NemoChonk-Nano-95B.nchv, 3.34 GB) ..."
    if ($DryRun) {
        Write-Info "[DryRun] Would run: `"$packExe`" --pack-vision `"$rawDir`" `"$nchvPath`""
    } else {
        & $packExe --pack-vision $rawDir $nchvPath
        if ($LASTEXITCODE -ne 0) { throw "nemo-pack --pack-vision failed with exit code $LASTEXITCODE" }
    }
}

if ($deleteRawAfter -and (Test-Path $rawDir)) {
    if ($DryRun) {
        Write-Info "[DryRun] Would remove temporary raw_hf folder ($rawDir)"
    } else {
        Write-Info "Cleaning up temporary 63.3 GB raw safetensors folder ..."
        Remove-Item -Recurse -Force $rawDir
    }
}

if (-not $hasNch3 -and $hasNch2) {
    Write-Info "Upgrading to lossless compact NCH3 (55.11 GB -> 52.05 GB, 100% bit-exact, ~40 s on NVMe) ..."
    if ($DryRun) {
        Write-Info "[DryRun] Would run: `"$packExe`" --upgrade-v3 `"$nch2Path`" `"$nch3Path`""
    } else {
        & $packExe --upgrade-v3 $nch2Path $nch3Path
        if ($LASTEXITCODE -ne 0) { throw "nemo-pack --upgrade-v3 failed with exit code $LASTEXITCODE" }
        if ($freshNch2) {
            Write-Info "Removing intermediate .nch2 after 100% bit-exact .nch3 verification ..."
            Remove-Item $nch2Path -Force -ErrorAction SilentlyContinue
        }
    }
} elseif ($hasNch3) {
    Write-Info "NCH3 compact model already packed — skipping."
}

# ============================================================================
# 6. Create One-Click Launchers & Desktop Shortcuts
# ============================================================================
Write-Step "6/6 Creating one-click launchers"

$optThreads = if ($logicalCores -ge 18) { 16 } else { [math]::Max(8, $logicalCores - 2) }
$optCtx     = if ($ramGB -ge 44 -or $ramGB -eq 0) { 262144 } else { 131072 }
$modelArg   = "NemoChonk-Nano-95B.gguf"

$stockCmd = Join-Path $InstallDir "Start-NemoHyper-Stock.cmd"
$ablitCmd = Join-Path $InstallDir "Start-NemoHyper-Uncensored.cmd"
$triCmd   = Join-Path $InstallDir "Start-NemoHyper-TriHybrid.cmd"

if ($wantStock) {
    Write-LauncherCmd -CmdPath $stockCmd -Title "nemo-hyper - Mistral 5 Nano (Stock)" -Alias "mistral-5-nano" `
        -ModelArg $modelArg -Threads $optThreads -CtxSize $optCtx -UseVision $wantVision -UseAblit $false -UseGpu $true
    Write-Info "Created: $stockCmd"
    if ($makeShortcuts -and -not $DryRun) {
        Create-DesktopShortcut "Mistral 5 Nano (Stock)" $stockCmd $InstallDir "Launch Mistral 5 Nano 95B-A7B (Stock) on Snapdragon NPU+GPU+CPU"
    }
}

if ($wantAblit) {
    Write-LauncherCmd -CmdPath $ablitCmd -Title "nemo-hyper - Mistral 5 Nano (Uncensored / OpenUncensored)" -Alias "mistral-5-nano-uncensored" `
        -ModelArg $modelArg -Threads $optThreads -CtxSize $optCtx -UseVision $wantVision -UseAblit $true -UseGpu $true
    Write-Info "Created: $ablitCmd"
    if ($makeShortcuts -and -not $DryRun) {
        Create-DesktopShortcut "Mistral 5 Nano (Uncensored)" $ablitCmd $InstallDir "Launch Mistral 5 Nano 95B-A7B (OpenUncensored 1 MB sidecar) on Snapdragon NPU+GPU+CPU"
    }
}

# Bonus Tri-Hybrid (NPU + Adreno GPU + CPU) launcher
Write-LauncherCmd -CmdPath $triCmd -Title "nemo-hyper - Mistral 5 Nano (Tri-Hybrid NPU+GPU+CPU)" -Alias "mistral-5-nano-trihybrid" `
    -ModelArg $modelArg -Threads $optThreads -CtxSize $optCtx -UseVision $wantVision -UseAblit $wantAblit -UseGpu $true

Write-Host ""
Write-Host "============================================================================" -ForegroundColor Green
Write-Host "  Installation Complete!" -ForegroundColor Green
Write-Host "============================================================================" -ForegroundColor Green
Write-Host ""
Write-Host "  Install folder : $InstallDir"
if ($wantStock) { Write-Host "  Launch Stock      : $stockCmd" -ForegroundColor Cyan }
if ($wantAblit) { Write-Host "  Launch Uncensored : $ablitCmd" -ForegroundColor Cyan }
Write-Host "  OpenAI API URL    : http://127.0.0.1:8080/v1" -ForegroundColor Gray
Write-Host "  Local Web UI      : $(Join-Path $InstallDir 'ui\chat.html')" -ForegroundColor Gray
Write-Host ""

if (-not $NoLaunch -and -not $DryRun) {
    $launchTarget = if ($wantAblit -and -not $wantStock) { $ablitCmd } elseif ($wantStock -and -not $wantAblit) { $stockCmd } else {
        $c = Read-Host "  Launch now? [1] Stock  [2] Uncensored  [N] Not now (default N)"
        if ($c.Trim() -eq "1") { $stockCmd } elseif ($c.Trim() -eq "2") { $ablitCmd } else { "" }
    }
    if ($launchTarget) {
        Start-Process -FilePath $launchTarget -WorkingDirectory $InstallDir
    }
}
