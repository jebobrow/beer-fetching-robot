@echo off
cd /d "%~dp0"
python -m scripts.update_cad
if errorlevel 1 (
  echo.
  echo CAD update failed. The previous model was restored automatically.
) else (
  echo.
  echo CAD update completed successfully.
)
pause
