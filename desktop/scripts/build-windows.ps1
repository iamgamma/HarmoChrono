# Build HarmoChrono Studio for Windows x64 (.exe NSIS setup + .msi installer) with DirectML GPU support.
param(
    [switch]$Cuda,
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$DesktopDir = Split-Path -Parent $PSScriptRoot
Push-Location $DesktopDir

try {
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        throw "Rust/Cargo is required. Install from https://rustup.rs"
    }
    if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
        throw "Node.js is required for Tauri CLI bundling. Install Node 20+ from https://nodejs.org"
    }

    $Features = if ($Cuda) { "directml,cuda" } else { "directml" }
    Write-Host "=== HarmoChrono Studio Windows Build (features: $Features) ===" -ForegroundColor Cyan

    if (-not (Test-Path "node_modules")) {
        npm install
    }

    if (-not $SkipTests) {
        Write-Host "Running Rust engine unit tests..." -ForegroundColor Yellow
        cargo test --no-run --manifest-path Cargo.toml --workspace --features $Features
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        $env:PATH = "$PWD\target\debug;$env:PATH"
        cargo test --manifest-path Cargo.toml --workspace --features $Features
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    Write-Host "Building Tauri v2 Windows installers (NSIS .exe + .msi)..." -ForegroundColor Yellow
    npx tauri build --no-bundle --features $Features
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $dlls = Get-ChildItem -Path "target\release\*.dll" -ErrorAction SilentlyContinue
    if ($dlls) {
        $stageDir = "src-tauri\.runtime-dlls"
        New-Item -ItemType Directory -Force -Path $stageDir | Out-Null
        $resMap = @{}
        foreach ($dll in $dlls) {
            Copy-Item -Force $dll.FullName -Destination (Join-Path $stageDir $dll.Name)
            $resMap[".runtime-dlls/$($dll.Name)"] = $dll.Name
        }
        $cfgPath = Join-Path $PWD "target\tauri-dll-resources.json"
        $override = @{ bundle = @{ resources = $resMap } } | ConvertTo-Json -Depth 5
        [System.IO.File]::WriteAllText($cfgPath, $override, (New-Object System.Text.UTF8Encoding($false)))
        Write-Host "Bundling runtime DLLs alongside executable: $($dlls.Name -join ', ')" -ForegroundColor Cyan
        npx tauri build --features $Features --config $cfgPath
    } else {
        npx tauri build --features $Features
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host ""
    Write-Host "Build complete! Installers are in:" -ForegroundColor Green
    Write-Host "  desktop/target/release/bundle/nsis/"
    Write-Host "  desktop/target/release/bundle/msi/"
} finally {
    if (Test-Path "src-tauri\.runtime-dlls") {
        Remove-Item -Recurse -Force "src-tauri\.runtime-dlls"
    }
    Pop-Location
}
