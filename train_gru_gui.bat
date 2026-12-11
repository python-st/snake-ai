@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PY=C:\Users\Administrator\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe

echo ============================================
echo  Snake DQN - CNN+GRU live training (CPU)
echo  Board + score curve + death-cause table
echo  Close the window to stop; progress is saved.
echo ============================================
echo.

if not exist "runs\live\live.npz" goto fresh
echo Resuming from runs\live\live.npz (add FRESH to start over)
set FRESHARG=
goto run

:fresh
echo Starting a brand new run
set FRESHARG=--fresh

:run
if /i "%~1"=="fresh" set FRESHARG=--fresh
"%PY%" watch_train.py --policy cnn_gru --backend torch --device cpu --gru 256 --r-proximity 0.02 %FRESHARG%
echo.
echo Training stopped (exit code %ERRORLEVEL%).
pause
