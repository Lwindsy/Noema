@echo off
REM Follow-up GAIA experiments for the fold gate (commit 0e609fd). Total hard budget: $1.10.
chcp 65001 >nul
cd /d "%~dp0.."
set PYTHONUTF8=1
echo === A: gated folding at 96K on the 36 tasks that folded in the pilot (budget $0.40) ===
python -m eval.run_gaia run --name gated96 --ids-file eval\subsets\pilot_folded.txt --types text --modes fold --max-turns 15 --context-window 96000 --timeout 600 --workers 3 --price-in 0.10 --price-out 0.50 --budget-usd 0.40
echo === B: context pressure, 28K window on the 37 long tasks, gated fold vs nofold (budget $0.70) ===
python -m eval.run_gaia run --name pressure28 --ids-file eval\subsets\long_tasks_24k.txt --types text --modes fold,nofold --max-turns 15 --context-window 28000 --timeout 600 --workers 3 --price-in 0.10 --price-out 0.50 --budget-usd 0.70
echo === A compared with the pilot ===
python -m eval.run_gaia compare --runs pilot:fold pilot:nofold gated96:fold --ids-file eval\subsets\pilot_folded.txt --price-in 0.10 --price-out 0.50
echo.
echo Done. Reports: eval\runs\gated96\report.md and eval\runs\pressure28\report.md
pause
