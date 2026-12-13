# Character Studio v2 launcher: start the local server if needed, ask it to start ComfyUI, open the page.
# Windows PowerShell 5 compatible. ASCII only.
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$logs = Join-Path $root 'logs'
$settingsFile = Join-Path $root 'settings\settings.json'
$serverScript = Join-Path $root 'server\app.py'
$serverLog = Join-Path $logs 'server.log'
$serverErrorLog = Join-Path $logs 'server-error.log'
$port = 8191
$python = (Get-Command python -ErrorAction Stop).Source

function Get-StudioState([int]$port) {
    try {
        return Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/state" -UseBasicParsing -TimeoutSec 5
    }
    catch {
        return $null
    }
}

function Show-StudioPage([string]$url) {
    # Chromium browsers expose inactive tabs through Windows UI Automation.
    # If the tab was closed (or cannot be reached), open the page normally.
    try {
        Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
        $tabName = New-Object System.Windows.Automation.PropertyCondition(
            [System.Windows.Automation.AutomationElement]::NameProperty, 'Character Studio v2')
        $tabType = New-Object System.Windows.Automation.PropertyCondition(
            [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
            [System.Windows.Automation.ControlType]::TabItem)
        $condition = New-Object System.Windows.Automation.AndCondition($tabName, $tabType)
        foreach ($browser in @(Get-Process -Name brave,chrome,msedge,firefox -ErrorAction SilentlyContinue)) {
            if ($browser.MainWindowHandle -eq 0) { continue }
            try {
                $window = [System.Windows.Automation.AutomationElement]::FromHandle($browser.MainWindowHandle)
                $tab = $window.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $condition)
                if ($null -eq $tab) { continue }
                $pattern = $null
                if ($tab.TryGetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern, [ref]$pattern)) {
                    $pattern.Select()
                }
                elseif ($tab.TryGetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern, [ref]$pattern)) {
                    $pattern.Invoke()
                }
                else { continue }
                $shell = New-Object -ComObject WScript.Shell
                [void]$shell.AppActivate($browser.Id)
                Write-Host 'Opened the existing Character Studio tab.'
                return
            }
            catch { continue }
        }
    }
    catch { }  # Accessibility support varies by browser and desktop session.
    Start-Process $url
}

$launchMutex = $null
$ownsLaunchMutex = $false
try {
    if (Test-Path -LiteralPath $settingsFile) {
        try {
            $saved = Get-Content -LiteralPath $settingsFile -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($null -ne $saved.port -and $saved.port -ge 1024 -and $saved.port -le 65535) {
                $port = [int]$saved.port
            }
            if ($saved.comfy_path) {
                $comfyPath = ([string]$saved.comfy_path).TrimEnd('\')
                $python = Join-Path (Split-Path -Parent $comfyPath) 'python_embeded\python.exe'
            }
        }
        catch {
            Write-Host "settings.json could not be read; using port $port and the default ComfyUI Python."
        }
    }

    $launchMutex = New-Object System.Threading.Mutex($false, "Local\CharacterStudioV2-Launcher-$port")
    try { $ownsLaunchMutex = $launchMutex.WaitOne(0) }
    catch [System.Threading.AbandonedMutexException] { $ownsLaunchMutex = $true }
    if (-not $ownsLaunchMutex) {
        Write-Host "Character Studio is already opening at http://127.0.0.1:$port/."
        exit 0
    }

    New-Item -ItemType Directory -Force -Path $logs | Out-Null
    try { Start-Transcript -Path (Join-Path $logs 'launcher.log') -Force | Out-Null } catch { }
    $state = Get-StudioState $port
    if ($null -ne $state -and $state.app -ne 'character-studio-v2') {
        throw "Port $port is used by another program. Change 'port' in settings\settings.json and start again."
    }

    # An older server keeps running after an update: restart it when a server or web file is newer than its start
    # (never while a run is active).
    if ($null -ne $state) {
        $newest = [DateTime]::MinValue
        foreach ($folder in @('server', 'web', 'comfyui')) {
            foreach ($file in @(Get-ChildItem -LiteralPath (Join-Path $root $folder) -File)) {
                if ($file.LastWriteTimeUtc -gt $newest) { $newest = $file.LastWriteTimeUtc }
            }
        }
        $started = [DateTime]::MinValue
        if ($state.startedUnix) { $started = [DateTime]::new(1970, 1, 1, 0, 0, 0, [DateTimeKind]::Utc).AddSeconds([double]$state.startedUnix) }
        if ($newest -gt $started) {
            if (($state.run -and $state.run.active) -or ($state.advisor -and $state.advisor.active) -or ($state.comfy -and $state.comfy.starting)) {
                Write-Host 'Character Studio is busy. The current server will keep running.'
            }
            else {
                Write-Host 'Character Studio v2 was updated: restarting its server.'
                $appScript = Join-Path $root 'server\app.py'
                Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
                    Where-Object { $_.CommandLine -and $_.CommandLine.IndexOf($appScript, [StringComparison]::OrdinalIgnoreCase) -ge 0 } |
                    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
                Start-Sleep -Seconds 2
                $state = $null
            }
        }
    }

    if ($null -eq $state) {
        $client = New-Object System.Net.Sockets.TcpClient
        try {
            $connection = $client.ConnectAsync('127.0.0.1', $port)
            try { $occupied = $connection.Wait(750) -and $client.Connected }
            catch { $occupied = $false }
        }
        finally { $client.Dispose() }
        if ($occupied) {
            throw "Port $port already has a local server. Open http://127.0.0.1:$port/ or wait for it to finish starting."
        }
        if (-not (Test-Path -LiteralPath $serverScript)) { throw "Server file not found: $serverScript" }
        if (-not (Test-Path -LiteralPath $python)) { throw "Portable Python not found at $python. Check comfy_path in settings\settings.json." }
        New-Item -ItemType Directory -Force -Path $logs | Out-Null

        $arguments = '-B -X utf8 -s "' + $serverScript + '"'
        $server = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $root `
            -WindowStyle Hidden -RedirectStandardOutput $serverLog -RedirectStandardError $serverErrorLog -PassThru

        $ready = $false
        for ($attempt = 0; $attempt -lt 30 -and -not $ready; $attempt++) {
            Start-Sleep -Seconds 1
            if ($server.HasExited) { throw "The Studio server stopped while starting. See $serverErrorLog" }
            $state = Get-StudioState $port
            if ($null -ne $state -and $state.app -eq 'character-studio-v2') { $ready = $true }
        }
        if (-not $ready) { throw "The Studio server did not answer on port $port within 30 seconds. See $serverErrorLog" }
        Write-Host "Character Studio v2 server started on port $port."
    }
    else {
        Write-Host "Character Studio v2 is already running on port $port."
    }

    if (-not ($state.comfy.online -or $state.comfy.starting)) {
        try {
            Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/comfy/start" -Method Post -UseBasicParsing `
                -TimeoutSec 10 -ContentType 'application/json' -Body '{}' | Out-Null
            Write-Host 'ComfyUI start requested. Its progress is shown in the Studio page.'
        }
        catch {
            Write-Warning "ComfyUI could not be started automatically ($($_.Exception.Message)). The Studio page shows the details."
        }
    }
    Show-StudioPage "http://127.0.0.1:$port/"
    exit 0
}
catch {
    Write-Host ''
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Logs folder: $logs"
    exit 1
}
finally {
    if ($ownsLaunchMutex) { $launchMutex.ReleaseMutex() }
    if ($null -ne $launchMutex) { $launchMutex.Dispose() }
}
