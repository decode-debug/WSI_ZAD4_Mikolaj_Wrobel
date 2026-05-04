$ErrorActionPreference = "Stop"

Write-Host "Tworzenie venv..."
python -m venv .venv

Write-Host "Aktywacja venv..."
& .\.venv\Scripts\Activate.ps1

Write-Host "Aktualizacja pip..."
python -m pip install --upgrade pip

Write-Host "Instalacja paczek..."
pip install -r requirements.txt
pip install jupyter

Write-Host ""
Write-Host "Gotowe! Aby aktywowac srodowisko recznie: .\.venv\Scripts\Activate.ps1"
