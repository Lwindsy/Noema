@echo off
REM Pilot GAIA eval: up to 40 text tasks x (fold, nofold), hard budget $1.80.
REM Re-running resumes where it stopped; raise --budget-usd to continue.
chcp 65001 >nul
cd /d "%~dp0.."
set PYTHONUTF8=1
python -m eval.run_gaia run --name pilot --types text --limit 40 --seed 42 --modes fold,nofold --max-turns 15 --context-window 96000 --timeout 600 --workers 2 --price-in 0.10 --price-out 0.50 --budget-usd 1.80
echo.
echo Done. Report: eval\runs\pilot\report.md
pause
