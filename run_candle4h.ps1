# 4h candle strategy: download 30-minute candles, then backtest 2023 and 2025.
#   $env:UPSTOX_ACCESS_TOKEN = "<your analytics token>"
#   powershell -ExecutionPolicy Bypass -File .\run_candle4h.ps1
# Stopped half way? Run it again: finished downloads are skipped.

$root = "C:\Project\wrsi_trader"
Set-Location $root
New-Item -ItemType Directory -Force logs | Out-Null
$ProgressPreference = "SilentlyContinue"

if (-not (Test-Path config\universe_history.json)) { Write-Host "STOP: config\universe_history.json is missing" -ForegroundColor Red; exit 1 }
if (-not $env:UPSTOX_ACCESS_TOKEN) { Write-Host "STOP: UPSTOX_ACCESS_TOKEN is not set in this window" -ForegroundColor Red; exit 1 }

$folders = @()
foreach ($y in 2023, 2025) {
    Write-Host "`n===== $y : download =====" -ForegroundColor Cyan
    python -u scripts\standalone\fetch_30m.py --start "$y-01-01" --end "$y-12-31"
    if ($LASTEXITCODE -ne 0) { Write-Host "STOP: download for $y not complete - run this script again" -ForegroundColor Red; exit 1 }

    foreach ($trigger in "close", "high") {
        $label = "buy_above_$trigger"
        python -u scripts\standalone\candle4h_backtest.py --start "$y-01-01" --end "$y-12-31" --set "entry.trigger=$trigger" --label $label | Tee-Object "logs\candle4h_${y}_$trigger.log"
        if ($LASTEXITCODE -ne 0) { Write-Host "STOP: backtest $y $label failed (message above)" -ForegroundColor Red; exit 1 }
        $folders += "state\candle4h_$y-01-01_$y-12-31_$label"
    }
}

Remove-Item candle4h_results.zip -ErrorAction SilentlyContinue
$logs = Get-ChildItem logs\candle4h_*.log | ForEach-Object { $_.FullName }
Compress-Archive -Path ($folders + $logs + "config\candle4h.json") -DestinationPath candle4h_results.zip
Write-Host "`nDone. Upload candle4h_results.zip" -ForegroundColor Green
