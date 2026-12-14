# 一键重新打包在线版静态站点 dist/ 并部署到 GitHub Pages (gh-pages 分支)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Python = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }
Write-Host "[1/3] 打包在线版静态站点到 dist/ ..."
& $Python scripts\build_html_reader.py --online --base-url "/dl-math-blog/"
if ($LASTEXITCODE -ne 0) { throw "打包 dist/ 失败" }

Write-Host "[2/3] 准备将 dist/ 推送到 origin/gh-pages ..."
$RemoteUrl = (git remote get-url origin).Trim()
if (-not $RemoteUrl) { throw "未找到 git remote origin" }

$GitPushArgs = @("-c", "http.version=HTTP/1.1", "-c", "http.postBuffer=52428800")
if ($env:GIT_SSL_CAINFO) {
    $GitPushArgs += @("-c", "http.sslBackend=openssl")
}

Push-Location "$RepoRoot\dist"
try {
    git init -b gh-pages | Out-Null
    git add -A
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    git commit -m "Deploy online site ($ts)" | Out-Null
    & git @GitPushArgs push --force $RemoteUrl gh-pages
    if ($LASTEXITCODE -ne 0) { throw "推送 gh-pages 分支失败" }
} finally {
    Pop-Location
    if (Test-Path "$RepoRoot\dist\.git") {
        Remove-Item "$RepoRoot\dist\.git" -Recurse -Force
    }
}

Write-Host "[3/3] 部署完成！在线地址：https://hqy031002.github.io/dl-math-blog/"
