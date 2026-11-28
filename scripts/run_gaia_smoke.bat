@echo off
REM Smoke test for the GAIA eval: 2 text tasks x (fold, nofold), hard budget $0.25.
chcp 65001 >nul
cd /d "%~dp0.."
set PYTHONUTF8=1
python -m eval.run_gaia run --name smoke --types text --limit 2 --modes fold,nofold --max-turns 15 --context-window 96000 --timeout 600 --price-in 0.10 --price-out 0.50 --budget-usd 0.25
echo.
echo Done. Report: eval\runs\smoke\report.md
pause
