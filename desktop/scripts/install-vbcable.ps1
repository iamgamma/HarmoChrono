# HarmoChrono Studio — Optional Windows Virtual Microphone Setup Helper (VB-Audio Virtual Cable)
# Downloads the official WHQL-signed VB-CABLE driver package and launches the x64 installer with UAC.
# After installing:
#   1. In HarmoChrono Studio, select Output = "CABLE Input (VB-Audio Virtual Cable)"
#   2. In Zoom / Discord / Microsoft Teams / Google Meet / OBS, select Microphone = "CABLE Output (VB-Audio Virtual Cable)"

$ErrorActionPreference = "Stop"

$Url = "https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack45.zip"
$WorkDir = Join-Path $env:TEMP ("HarmoChrono_VBCable_" + [guid]::NewGuid().ToString("N"))
$ZipPath = Join-Path $WorkDir "VBCABLE_Driver_Pack45.zip"

Write-Host "=== HarmoChrono Studio: VB-Audio Virtual Cable Setup ===" -ForegroundColor Cyan
Write-Host "Downloading official WHQL-signed VB-CABLE driver from vb-audio.com..."
New-Item -ItemType Directory -Path $WorkDir -Force | Out-Null

Invoke-WebRequest -Uri $Url -OutFile $ZipPath -UseBasicParsing
Expand-Archive -Path $ZipPath -DestinationPath $WorkDir -Force

$Installer = Join-Path $WorkDir "VBCABLE_Setup_x64.exe"
if (-not (Test-Path $Installer)) {
    throw "Could not find VBCABLE_Setup_x64.exe inside downloaded archive."
}

Write-Host "Launching VBCABLE_Setup_x64.exe (UAC administrator approval required)..." -ForegroundColor Yellow
Start-Process -FilePath $Installer -Verb RunAs -Wait

Write-Host ""
Write-Host "Done! Next steps:" -ForegroundColor Green
Write-Host "  1. Click the Refresh icon in HarmoChrono Studio to detect 'CABLE Input (VB-Audio Virtual Cable)'."
Write-Host "  2. Click 'Start Mic -> Virtual Mic' in HarmoChrono Studio."
Write-Host "  3. In Zoom / Discord / Teams / OBS, choose Microphone = 'CABLE Output (VB-Audio Virtual Cable)'."
