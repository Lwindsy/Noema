@echo off
REM Pilot GAIA eval: all 103 text tasks x (fold, nofold), hard budget $1.80.
REM Smoke run measured ~$0.009 per task run, so this should finish under budget.
REM Re-running resumes where it stopped; raise --budget-usd to continue.
chcp 65001 >nul
cd /d "%~dp0.."
set PYTHONUTF8=1
python -m eval.run_gaia run --name pilot --types text --modes fold,nofold --max-turns 15 --context-window 96000 --timeout 600 --workers 3 --price-in 0.10 --price-out 0.50 --budget-usd 1.80
echo.
echo Done. Report: eval\runs\pilot\report.md
pause
