$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path "data/otto" | Out-Null
python -m pip install --upgrade kaggle
if (-not (Test-Path "data/otto/train.jsonl")) {
  kaggle competitions download -c otto-recommender-system -p data/otto
  Expand-Archive -Path "data/otto/otto-recommender-system.zip" -DestinationPath "data/otto" -Force
} else {
  Write-Host "Found data/otto/train.jsonl; skipping download."
}
if (-not (Test-Path "data/otto/train.jsonl")) { throw "train.jsonl was not found after download/extraction." }
Write-Host "OTTO data ready at data/otto/train.jsonl"
