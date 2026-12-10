# Push using GH_TOKEN (set in THIS terminal only — never in chat or git).
#   cd "C:\Users\Admin\Desktop\CAPSTONE PROJECT"
#   $env:GH_TOKEN = "ghp_...."
#   .\scripts\push_to_github.ps1 -Username meh2023 -RepoName cx-support-copilot

param(
    [Parameter(Mandatory = $true)]
    [string]$Username,
    [Parameter(Mandatory = $true)]
    [string]$RepoName,
    [switch]$Private
)

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
$env:Path = "C:\Program Files\Git\bin;C:\Program Files\GitHub CLI;" + $env:Path
Set-Location $root

if (-not $env:GH_TOKEN) {
    throw "Set GH_TOKEN in this terminal first (do not paste it in chat)."
}

$remote = "https://github.com/$Username/$RepoName.git"

& gh auth status
if ($LASTEXITCODE -ne 0) {
    throw "GH_TOKEN invalid or missing repo scope. Create a new classic token with 'repo' enabled."
}

if (git remote get-url origin 2>$null) {
    git remote set-url origin $remote
} else {
    git remote add origin $remote
}

$exists = $false
& gh repo view "$Username/$RepoName" 2>$null | Out-Null
if ($LASTEXITCODE -eq 0) { $exists = $true }

if (-not $exists) {
    if ($Private) {
        & gh repo create $RepoName --private --source=. --remote=origin --push
    } else {
        & gh repo create $RepoName --public --source=. --remote=origin --push
    }
} else {
    & git push -u origin main
}

& git remote set-url origin $remote
Write-Host "Published: https://github.com/$Username/$RepoName"
Write-Host "Revoke this token after verifying the repo, then create a new one if needed."