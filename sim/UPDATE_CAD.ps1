Set-Location $PSScriptRoot
python -m scripts.update_cad
if ($LASTEXITCODE -ne 0) {
    Write-Host "`nCAD update failed. The previous model was restored automatically." -ForegroundColor Red
    exit $LASTEXITCODE
}
Write-Host "`nCAD update completed successfully." -ForegroundColor Green
