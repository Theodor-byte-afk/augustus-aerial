# ============================================================
# Augustus Aerial – Git einrichten (einmalig ausführen)
# Rechtsklick auf diese Datei -> "Mit PowerShell ausführen"
# oder im Ordner:  powershell -ExecutionPolicy Bypass -File .\setup_git.ps1
# ============================================================
$ErrorActionPreference = "Continue"
$root = $PSScriptRoot
Set-Location -LiteralPath $root
Start-Transcript -Path (Join-Path $root "setup_git_log.txt") -Force | Out-Null
Write-Host "Projektordner: $root" -ForegroundColor Cyan

# --- 1. Git vorhanden? Sonst installieren ---
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "Git fehlt – installiere über winget ..." -ForegroundColor Yellow
    winget install --id Git.Git -e --source winget --accept-package-agreements --accept-source-agreements
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        Write-Host "Git wurde installiert, ist aber in diesem Fenster noch nicht bekannt. Bitte Fenster schließen und Skript erneut starten." -ForegroundColor Red
        Stop-Transcript | Out-Null; exit 1
    }
}
git --version

# --- 2. Name und E-Mail für Commits ---
if (-not (git config --global user.name))  { git config --global user.name  "Theo Dietzel" }
if (-not (git config --global user.email)) { git config --global user.email "dietzeltheodor@gmail.com" }
git config --global core.autocrlf true
git config --global init.defaultBranch main

# --- 3. Repo anlegen ---
if (Test-Path -LiteralPath (Join-Path $root ".git")) {
    Write-Host "Hier gibt es schon ein Git-Repo – überspringe 'git init'." -ForegroundColor Yellow
} else {
    git init -b main
}

# --- 4. Sicherheitscheck: keine Geheimnisse, keine Riesendateien ---
git add -A
$staged = git diff --cached --name-only
$bad = $staged | Where-Object { $_ -match '(^|/)\.env$|kaggle\.json|\.key$' }
if ($bad) { Write-Host "STOPP: Geheimnisse würden committet:`n$bad" -ForegroundColor Red; git reset -q; Stop-Transcript | Out-Null; exit 1 }
$big = foreach ($f in $staged) {
    $p = Join-Path $root $f
    if ((Test-Path -LiteralPath $p) -and ((Get-Item -LiteralPath $p).Length -gt 50MB)) { $f }
}
if ($big) { Write-Host "STOPP: Dateien über 50 MB – bitte in .gitignore aufnehmen:`n$big" -ForegroundColor Red; git reset -q; Stop-Transcript | Out-Null; exit 1 }
Write-Host ("Dateien im ersten Commit: " + ($staged | Measure-Object).Count) -ForegroundColor Cyan

# --- 5. Erster Commit ---
if (-not (git rev-parse --verify HEAD 2>$null)) {
    git commit -m "init: Augustus Aerial Software unter Versionskontrolle, Regeln für 3 Agenten"
}

# --- 6. Ein Branch + Worktree je Agent ---
$wtRoot = Join-Path (Split-Path $root -Parent) "augustus-worktrees"
New-Item -ItemType Directory -Force -Path $wtRoot | Out-Null
foreach ($name in @("wahrnehmung","lagebild","plattform")) {
    $branch = "agent/$name"
    $path = Join-Path $wtRoot $name
    if (Test-Path -LiteralPath $path) { Write-Host "Worktree $name existiert schon." -ForegroundColor Yellow; continue }
    if (git branch --list $branch) { git worktree add "$path" $branch }
    else { git worktree add -b $branch "$path" main }
    Write-Host "Agent $name -> $path (Branch $branch)" -ForegroundColor Green
}

Write-Host ""
Write-Host "Fertig. Öffne jeden Agenten in seinem eigenen Ordner:" -ForegroundColor Cyan
git worktree list
Write-Host ""
Write-Host "Hinweis: Modelle, Datensätze und Simulatoren liegen nur hier im Hauptordner (nicht in Git)."
Write-Host "Die Agenten-Ordner greifen darauf über Pfade in .env bzw. Konfiguration zu."
Stop-Transcript | Out-Null
Start-Sleep -Seconds 8
