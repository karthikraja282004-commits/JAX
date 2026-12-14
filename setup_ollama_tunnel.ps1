param(
    [string]$Hostname = "",
    [string]$TunnelName = "jax-ollama",
    [switch]$SetupOnly
)

$ErrorActionPreference = "Stop"

$cf = "$env:USERPROFILE\.local\bin\cloudflared.exe"
if (-not (Test-Path $cf)) {
    $cmd = Get-Command cloudflared -ErrorAction SilentlyContinue
    if (-not $cmd) {
        throw "cloudflared not found. Expected at $cf"
    }
    $cf = $cmd.Source
}

if (-not $Hostname) {
    $Hostname = Read-Host "Enter your Cloudflare domain/subdomain for Ollama (e.g. ollama.yourdomain.com)"
}
$Hostname = ($Hostname -replace '^https?://', '').Trim().TrimEnd('/')
if (-not $Hostname) {
    throw "A valid hostname is required (e.g. ollama.yourdomain.com)."
}

$cfDir = Join-Path $env:USERPROFILE ".cloudflared"
if (-not (Test-Path $cfDir)) {
    New-Item -ItemType Directory -Path $cfDir -Force | Out-Null
}

$certPath = Join-Path $cfDir "cert.pem"
if (-not (Test-Path $certPath)) {
    Write-Host "Opening Cloudflare browser login to authorize your domain..." -ForegroundColor Cyan
    & $cf tunnel login
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $certPath)) {
        throw "Cloudflare login did not produce $certPath."
    }
}

$existing = (& $cf tunnel list --name $TunnelName --output json | ConvertFrom-Json)
if (-not $existing -or $existing.Count -eq 0) {
    Write-Host "Creating named Cloudflare tunnel '$TunnelName'..." -ForegroundColor Cyan
    & $cf tunnel create $TunnelName
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create tunnel '$TunnelName'."
    }
    $existing = (& $cf tunnel list --name $TunnelName --output json | ConvertFrom-Json)
}

$tunnelId = $existing[0].id
if (-not $tunnelId) {
    throw "Could not resolve tunnel ID for '$TunnelName'."
}
$credFile = Join-Path $cfDir "$tunnelId.json"
if (-not (Test-Path $credFile)) {
    throw "Tunnel credentials file missing: $credFile"
}

Write-Host "Routing DNS https://$Hostname -> tunnel $TunnelName ($tunnelId)..." -ForegroundColor Cyan
& $cf tunnel route dns --overwrite-dns $TunnelName $Hostname
if ($LASTEXITCODE -ne 0) {
    throw "Failed to bind DNS route for $Hostname."
}

$configPath = Join-Path $cfDir "config.yml"
if (Test-Path $configPath) {
    Copy-Item $configPath "$configPath.bak" -Force
}

$yaml = @"
tunnel: $tunnelId
credentials-file: $credFile

ingress:
  - hostname: $Hostname
    service: http://127.0.0.1:11434
    originRequest:
      httpHostHeader: localhost:11434
  - service: http_status:404
"@
$utf8NoBom = New-Object System.Text.UTF8Encoding $false
[System.IO.File]::WriteAllText($configPath, $yaml, $utf8NoBom)

& $cf tunnel --config $configPath ingress validate
if ($LASTEXITCODE -ne 0) {
    throw "Ingress validation failed for $configPath."
}

$envPath = Join-Path $PSScriptRoot ".env"
$permanentUrl = "https://$Hostname"
if (Test-Path $envPath) {
    $lines = Get-Content $envPath
    $updated = $false
    $newLines = foreach ($line in $lines) {
        if ($line -match '^OLLAMA_BASE_URL=') {
            $updated = $true
            "OLLAMA_BASE_URL=$permanentUrl"
        } else {
            $line
        }
    }
    if (-not $updated) {
        $newLines += "OLLAMA_BASE_URL=$permanentUrl"
    }
    [System.IO.File]::WriteAllText($envPath, ($newLines -join [Environment]::NewLine) + [Environment]::NewLine, $utf8NoBom)
    Write-Host "Updated $envPath -> OLLAMA_BASE_URL=$permanentUrl" -ForegroundColor Green
}

Write-Host ""
Write-Host "Permanent Ollama URL ready: $permanentUrl" -ForegroundColor Green
Write-Host "Optional (auto-start on Windows boot from Admin PowerShell): cloudflared --config `"$configPath`" service install" -ForegroundColor Yellow

if (-not $SetupOnly) {
    Write-Host "Starting tunnel now (keep this window open while serving Ollama)..." -ForegroundColor Cyan
    & $cf tunnel --config $configPath run $TunnelName
}
