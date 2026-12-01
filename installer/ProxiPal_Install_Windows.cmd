<# : ---------------------------------------------------------------------------
@echo off
rem  ProxiPal installer for Windows - download this file and double-click it.
rem  This top block is the double-click launcher; everything after it is
rem  PowerShell (PowerShell reads this block as a comment).
setlocal
set "PP_SELF=%~f0"
powershell.exe -NoLogo -NoProfile -Command "& ([ScriptBlock]::Create([IO.File]::ReadAllText($env:PP_SELF))) %*"
set "PP_EXIT=%ERRORLEVEL%"
if defined PP_NOPAUSE exit /b %PP_EXIT%
rem  Leave the window open at a prompt so the output can be scrolled back.
echo.
echo  Finished. Scroll up to review the output.
echo  Close this window, or type EXIT, when you are done.
echo.
cmd /k
exit /b %PP_EXIT%
--------------------------------------------------------------------------- #>

<#
ProxiPal installer (Windows)

Install (double-click):
  1. Asks for a mode (research = default, or dev) and an install folder
  2. Installs Miniforge (Python) into your user profile if it isn't there
  3. Installs Git for Windows for your user only if Git isn't there
  4. Creates a Python environment for ProxiPal (proxipal-env)
  5. Clones ProxiPal into <install folder>\proxipal-rm (or proxipal-dev)
  6. Runs proxipal_setup.py: sets the mode, installs packages, and registers
     the 'ProxiPal' Jupyter kernel
  7. Asks how you will work: your own editor / Jupyter, or VS Code (installs
     VS Code per-user if needed, its extensions, and opens the workspace)
No administrator rights are needed.

Install record and uninstall:
  Before creating anything, the installer writes it to an install record in
  %LOCALAPPDATA%\ProxiPal\installs. The record is used to:
    - clean up if a step fails (you are asked first)
    - clean up an install that was interrupted (window closed, security
      software); the next run of the installer offers this
    - uninstall: 'Uninstall proxipal-rm.cmd' next to the install folder
  Only things this installer created are removed. Miniforge, Git and VS Code
  are only removed if this installer installed them and you agree.

Optional arguments (mainly for testing):
  -InstallPath <folder>   -Mode research|dev   -Editor own|vscode
  -RepoUrl <url>          -Branch <name>       -EnvName <conda env name>
  -NoLaunch               don't open VS Code at the end
  -Yes                    accept all defaults (no prompts)
  -Uninstall [-Target <install folder>]
  -TestFailAt <step>      simulate a failure after a step
  -TestKillAt <step>      simulate the installer being killed after a step
     steps: miniforge, git, env, clone, setup, vscode, extensions
#>
param(
    [string]$InstallPath,
    [ValidateSet('research', 'dev')][string]$Mode,
    [string]$RepoUrl = 'https://github.com/proxipal-pcr/proxipal.git',
    [string]$Branch = 'main',
    [string]$EnvName = 'proxipal-env',
    [string]$PythonVersion = '3.12',
    [ValidateSet('own', 'vscode')][string]$Editor,
    [switch]$NoLaunch,
    [switch]$Uninstall,
    [string]$Target,
    [switch]$Yes,
    [string]$TestFailAt,
    [string]$TestKillAt
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # much faster downloads in PowerShell 5.1
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
[Net.WebRequest]::DefaultWebProxy.Credentials = [Net.CredentialCache]::DefaultNetworkCredentials  # corporate proxies

# Set by 'Uninstall <folder>.cmd'.
if ($env:PP_UNINSTALL -eq '1') { $Uninstall = $true }
if (-not $Target -and $env:PP_TARGET) { $Target = $env:PP_TARGET }

$GuideUrl = 'https://github.com/proxipal-pcr/proxipal/blob/main/GETTING_STARTED.md'
$LogKind = if ($Uninstall) { 'uninstall' } else { 'install' }
$LogFile = Join-Path $env:TEMP ('ProxiPal_{0}_{1:yyyyMMdd_HHmmss}.log' -f $LogKind, (Get-Date))
$RecordDir = Join-Path $env:LOCALAPPDATA 'ProxiPal\installs'
$script:Record = $null
$script:RecordPath = $null
$script:Stage = 'proxipal'
$script:CleanedUp = $false

# ---------------------------------------------------------------- helpers

function Write-Step([string]$Text) { Write-Host ''; Write-Host "==> $Text" -ForegroundColor Cyan }
function Write-Info([string]$Text) { Write-Host "    $Text" }
function Write-Warn([string]$Text) { Write-Host "    WARNING: $Text" -ForegroundColor Yellow }

function Read-Answer([string]$Question, [string]$Default) {
    if ($Yes) { return $Default }
    $a = Read-Host "$Question"
    $result = if ([string]::IsNullOrWhiteSpace($a)) { $Default } else { $a.Trim() }
    # The log doesn't capture typed answers, so repeat the answer used.
    $shown = if ([string]::IsNullOrWhiteSpace($a)) { "$result (default)" } else { $result }
    Write-Host "    (answer: $shown)" -ForegroundColor DarkGray
    return $result
}

# Yes/no question; the question text shows the default, e.g. "[Y/n]".
function Confirm-Choice([string]$Question, [bool]$Default) {
    $d = if ($Default) { 'y' } else { 'n' }
    return (Read-Answer $Question $d).ToLower().StartsWith('y')
}

function Test-Fail([string]$Step) {
    if ($TestFailAt -and $TestFailAt -eq $Step) { throw "Simulated failure after step '$Step' (-TestFailAt)." }
    if ($TestKillAt -and $TestKillAt -eq $Step) {
        Write-Host "Simulating the installer being killed after step '$Step' (-TestKillAt)." -ForegroundColor Red
        [Environment]::Exit(9)
    }
}

# Runs a program, echoes its output, and throws if it fails.
function Invoke-Native([string]$Exe, [string[]]$Arguments, [string]$What) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        # Drop Node.js deprecation notices that VS Code's 'code' command prints.
        & $Exe @Arguments 2>&1 | ForEach-Object { "$_" } |
            Where-Object { $_ -notmatch 'DeprecationWarning|--trace-deprecation' } |
            ForEach-Object { Write-Host "    $_" }
        $code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $old }
    if ($code -ne 0) { throw "$What failed (exit code $code)." }
}

function Save-Download([string]$Url, [string]$Name) {
    $dest = Join-Path $env:TEMP $Name
    Write-Info "Downloading $Url"
    Invoke-WebRequest -Uri $Url -OutFile $dest -UseBasicParsing
    return $dest
}

function Remove-Tree([string]$Path) {
    if ($Path -and (Test-Path -LiteralPath $Path)) { Remove-Item -LiteralPath $Path -Recurse -Force }
}

# Miniforge only (not Anaconda/Miniconda, which may need a licence).
function Find-Miniforge {
    $candidates = @(
        (Join-Path $env:USERPROFILE 'Miniforge3'),
        (Join-Path $env:LOCALAPPDATA 'miniforge3'),
        (Join-Path $env:ProgramData 'miniforge3')
    )
    foreach ($c in $candidates) {
        if (Test-Path (Join-Path $c 'Scripts\conda.exe')) { return (Resolve-Path $c).Path }
    }
    return $null
}

function Find-VSCode {
    $cmd = Get-Command code.cmd -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($c in @((Join-Path $env:LOCALAPPDATA 'Programs\Microsoft VS Code\bin\code.cmd'),
                     (Join-Path $env:ProgramFiles 'Microsoft VS Code\bin\code.cmd'))) {
        if (Test-Path $c) { return $c }
    }
    return $null
}

function Get-VSCodeExtensions([string]$Code) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { return @(& $Code --list-extensions 2>$null | ForEach-Object { "$_".Trim().ToLower() }) }
    finally { $ErrorActionPreference = $old }
}

function Find-Git {
    $cmd = Get-Command git.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($c in @((Join-Path $env:LOCALAPPDATA 'Programs\Git\cmd\git.exe'),
                     (Join-Path $env:ProgramFiles 'Git\cmd\git.exe'))) {
        if (Test-Path $c) { return $c }
    }
    return $null
}

# ---------------------------------------------------------------- install record
# One JSON file per install in %LOCALAPPDATA%\ProxiPal\installs. Items are
# written BEFORE each thing is created, so even a killed install can be
# cleaned up. Items are plain data; Invoke-Cleanup knows how to remove each type.

function Get-RecordPath([string]$TargetPath) {
    $sha = [Security.Cryptography.SHA1]::Create()
    $bytes = $sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($TargetPath.TrimEnd('\').ToLowerInvariant()))
    $id = -join ($bytes[0..7] | ForEach-Object { $_.ToString('x2') })
    return (Join-Path $RecordDir "install_$id.json")
}

function Save-RecordAt($Record, [string]$Path) {
    if (-not (Test-Path $RecordDir)) { New-Item -ItemType Directory -Path $RecordDir -Force | Out-Null }
    $json = $Record | ConvertTo-Json -Depth 6
    [IO.File]::WriteAllText($Path, $json, (New-Object Text.UTF8Encoding $false))
}

function Save-Record { Save-RecordAt $script:Record $script:RecordPath }

function Add-RecordItem([hashtable]$Item) {
    $Item.stage = $script:Stage
    [void]$script:Record.items.Add($Item)
    Save-Record
}

function Read-Record([string]$Path) {
    $r = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
    $items = New-Object System.Collections.ArrayList
    foreach ($i in @($r.items)) { if ($i) { [void]$items.Add($i) } }
    $r.items = $items
    return $r
}

function Get-AllRecords {
    if (-not (Test-Path $RecordDir)) { return @() }
    $out = @()
    foreach ($f in Get-ChildItem -LiteralPath $RecordDir -Filter 'install_*.json') {
        try { $out += [pscustomobject]@{ Path = $f.FullName; Record = (Read-Record $f.FullName) } }
        catch { Write-Warn "Ignoring unreadable install record $($f.FullName)" }
    }
    return $out
}

# Other installs (by target folder) that use the same Python environment.
function Get-OtherInstallsUsingEnv([string]$Prefix, [string]$ExceptPath) {
    if (-not $Prefix) { return @() }
    return @(Get-AllRecords | Where-Object { $_.Path -ine $ExceptPath -and $_.Record.envPrefix -ieq $Prefix } |
             ForEach-Object { $_.Record.target })
}

function Test-OtherVSCodeInstalls([string]$ExceptPath) {
    return [bool](@(Get-AllRecords | Where-Object { $_.Path -ine $ExceptPath -and $_.Record.editor -eq 'vscode' }).Count)
}

# Removes what a record lists, newest first.
#   $Why   'rollback'  - an install that failed or was interrupted
#          'uninstall' - asks before removing shared apps and the environment
#   $Stage only remove items of this stage (e.g. 'vscode'); empty = all
# Items that fail to be removed stay in the record for a later attempt.
function Invoke-Cleanup($Record, [string]$Path, [string]$Why, [string]$Stage) {
    $keep = New-Object System.Collections.ArrayList
    $items = @($Record.items)
    $others = Get-OtherInstallsUsingEnv $Record.envPrefix $Path
    $appNames = @{ miniforge = 'Miniforge (Python)'; git = 'Git for Windows'; vscode = 'VS Code' }
    for ($i = $items.Count - 1; $i -ge 0; $i--) {
        $it = $items[$i]
        if ($Stage -and $it.stage -ne $Stage) { [void]$keep.Insert(0, $it); continue }
        try {
            switch ($it.type) {
                'uninstaller' {
                    if (Test-Path -LiteralPath $it.path) { Write-Info "Removing $($it.path)"; Remove-Item -LiteralPath $it.path -Force }
                }
                'clone' {
                    if (Test-Path -LiteralPath $it.path) { Write-Info "Removing $($it.path)"; Remove-Tree $it.path }
                }
                'folder' {
                    if ((Test-Path -LiteralPath $it.path) -and -not (Get-ChildItem -LiteralPath $it.path -Force)) {
                        Write-Info "Removing empty folder $($it.path)"; Remove-Item -LiteralPath $it.path -Force
                    }
                }
                'kernel' {
                    if ($others.Count) {
                        Write-Info "Keeping the ProxiPal Jupyter kernel (also used by $($others -join ', '))"
                    } elseif (Test-Path -LiteralPath $it.path) {
                        $spec = Join-Path $it.path 'kernel.json'
                        $pointsTo = $null
                        if (Test-Path $spec) { $pointsTo = @((Get-Content $spec -Raw | ConvertFrom-Json).argv)[0] }
                        if (-not $pointsTo -or $pointsTo -ieq $it.python) {
                            Write-Info 'Removing the ProxiPal Jupyter kernel'; Remove-Tree $it.path
                        } else {
                            Write-Info "Keeping the ProxiPal Jupyter kernel (it now points to $pointsTo)"
                        }
                    }
                }
                'conda-env' {
                    if ($others.Count) {
                        Write-Info "Keeping Python environment $($it.name) (also used by $($others -join ', '))"
                    } elseif (Test-Path -LiteralPath $it.prefix) {
                        if ($Why -eq 'rollback' -or (Confirm-Choice "    Remove the Python environment '$($it.name)'? [Y/n]" $true)) {
                            Write-Info "Removing Python environment $($it.prefix)"
                            if (Test-Path $it.conda) { Invoke-Native $it.conda @('env', 'remove', '-y', '-p', $it.prefix) 'Removing the environment' }
                            Remove-Tree $it.prefix
                        }
                    }
                }
                'vscode-extension' {
                    if ((Test-Path $it.code) -and ((Get-VSCodeExtensions $it.code) -contains $it.id)) {
                        $mine = $it.id -eq 'proxipal.proxipal-vscode'
                        $remove = $Why -eq 'rollback'
                        if (-not $remove -and $mine) { $remove = -not (Test-OtherVSCodeInstalls $Path) }
                        if (-not $remove -and -not $mine) { $remove = Confirm-Choice "    Also uninstall the VS Code extension $($it.id)? [y/N]" $false }
                        if ($remove) { Write-Info "Uninstalling VS Code extension $($it.id)"; Invoke-Native $it.code @('--uninstall-extension', $it.id) "Uninstalling $($it.id)" }
                    }
                }
                { $_ -in 'miniforge', 'git', 'vscode' } {
                    $name = $appNames[$it.type]
                    if (Test-Path -LiteralPath $it.path) {
                        $shared = ($it.type -eq 'miniforge') -and $others.Count
                        $remove = $false
                        if ($shared) { Write-Info "Keeping $name (used by other ProxiPal installs)" }
                        elseif ($Why -eq 'rollback') { $remove = $true }
                        else { $remove = Confirm-Choice "    Also uninstall $name? Other programs may use it. [y/N]" $false }
                        if ($remove) {
                            Write-Info "Uninstalling $name"
                            if ($it.type -eq 'miniforge') {
                                $un = Join-Path $it.path 'Uninstall-Miniforge3.exe'
                                if (Test-Path $un) { Start-Process -FilePath $un -ArgumentList '/S' -Wait }
                                Remove-Tree $it.path
                            } else {
                                $un = Join-Path $it.path 'unins000.exe'
                                if (Test-Path $un) { Start-Process -FilePath $un -ArgumentList '/VERYSILENT /NORESTART /SUPPRESSMSGBOXES' -Wait }
                            }
                        }
                    }
                }
            }
        } catch {
            Write-Warn "Could not remove $($it.type) ($($it.path)$($it.prefix)$($it.id)): $($_.Exception.Message)"
            [void]$keep.Insert(0, $it)
        }
    }
    $Record.items = $keep
    if ($keep.Count -eq 0 -and -not $Stage) { Remove-Item -LiteralPath $Path -Force -ErrorAction SilentlyContinue }
    else { Save-RecordAt $Record $Path }
    if ($keep | Where-Object { -not $Stage -or $_.stage -eq $Stage }) {
        Write-Warn "Some items could not be removed; they stay listed in $Path for the next attempt."
    }
}

# At start-up: offer to clean up installs that never finished, and installs
# whose folder has been deleted by hand.
function Resolve-OldInstalls {
    foreach ($e in @(Get-AllRecords)) {
        $r = $e.Record
        if ($r.status -ne 'complete') {
            $stageOnly = if ($r.status -eq 'vscode') { 'vscode' } else { $null }
            Write-Step 'An earlier install did not finish'
            Write-Info "The install to $($r.target) stopped before it completed."
            Write-Info 'This happens if the window was closed, or if security software stopped the installer.'
            Write-Info 'If security software blocked it, please use the conventional install instead:'
            Write-Info "  $GuideUrl"
            if (Confirm-Choice '    Remove what that install created? [Y/n]' $true) {
                Invoke-Cleanup $r $e.Path 'rollback' $stageOnly
                if ($stageOnly) { $r.status = 'complete'; Save-RecordAt $r $e.Path }
            }
        } elseif (-not (Test-Path -LiteralPath $r.target)) {
            Write-Step 'A ProxiPal install folder was deleted'
            Write-Info "$($r.target) no longer exists, but things installed with it may remain."
            if (Confirm-Choice '    Clean those up now? [Y/n]' $true) { Invoke-Cleanup $r $e.Path 'uninstall' $null }
        }
    }
}

# ---------------------------------------------------------------- install

function Install-ProxiPal {
    Write-Host ''
    Write-Host 'ProxiPal installer' -ForegroundColor Green
    Write-Host 'Sets up Python, Git and ProxiPal in your user profile. No admin rights needed.'
    Write-Host 'At each question, press Enter to accept the answer shown in [brackets].'
    Write-Info "Log file: $LogFile"

    Resolve-OldInstalls

    # --- 1. Questions
    if (-not $Mode) {
        Write-Step 'Mode'
        Write-Info 'research    - git push disabled. Safe for analysis and real data. (recommended)'
        Write-Info 'development - git push enabled. Only if you will publish code to GitHub.'
        $m = (Read-Answer '    Mode: [R]esearch or [D]evelopment [R]' 'r').ToLower()
        $Mode = if ($m.StartsWith('d')) { 'dev' } else { 'research' }
    }
    $folderName = if ($Mode -eq 'dev') { 'proxipal-dev' } else { 'proxipal-rm' }

    # Ask for a folder until it is a recommended one, or the user confirms or exits.
    Write-Step 'Install location'
    $default = Join-Path $env:USERPROFILE 'ProxiPal'
    $oneDrives = @($env:OneDrive, $env:OneDriveCommercial, $env:OneDriveConsumer) | Where-Object { $_ }
    while ($true) {
        if (-not $InstallPath) {
            Write-Info "Suggested folder: $default"
            $InstallPath = Read-Answer '    Press Enter to accept, or type a different folder path' $default
        }
        $InstallPath = [IO.Path]::GetFullPath([Environment]::ExpandEnvironmentVariables($InstallPath)).TrimEnd('\')
        $Target = Join-Path $InstallPath $folderName

        $problems = @()
        foreach ($od in $oneDrives) {
            if ($InstallPath.StartsWith($od, [StringComparison]::OrdinalIgnoreCase)) {
                $problems += 'This folder is inside OneDrive, which would sync tens of thousands of files and can lock files while they install.'
                break
            }
        }
        if ($InstallPath.Length -gt 100) {
            $problems += 'This path is long; Windows limits paths to 260 characters, which some files may exceed.'
        }
        # An existing install can't be installed over, so it can't be confirmed.
        $exists = Test-Path $Target
        if ($exists) {
            $problems += "$Target already exists. To update an existing install, run 'git pull' and 'python proxipal_setup.py' inside it instead."
        }
        if (-not $problems) { break }

        foreach ($p in $problems) { Write-Warn $p }
        if ($Yes) { throw 'The install folder is not recommended (see warnings above); run again with a different -InstallPath.' }
        if ($exists) {
            $c = (Read-Answer '    [R]e-enter a different folder, or [E]xit the installer? [R]' 'r').ToLower()
        } else {
            $c = (Read-Answer '    [C]ontinue with this folder, [R]e-enter a different folder, or [E]xit the installer? [R]' 'r').ToLower()
            if ($c.StartsWith('c')) { Write-Info "Continuing with $InstallPath"; break }
        }
        if ($c.StartsWith('e')) { Write-Info 'Exited; nothing was changed.'; return 0 }
        $InstallPath = $null
    }

    $Miniforge = Find-Miniforge
    $GitExe = Find-Git
    Write-Step 'Summary'
    Write-Info "ProxiPal will be installed to: $Target  ($Mode mode)"
    Write-Info ('Python (Miniforge):  ' + $(if ($Miniforge) { "use existing $Miniforge" } else { 'install to ' + (Join-Path $env:USERPROFILE 'Miniforge3') }))
    Write-Info ('Git:                 ' + $(if ($GitExe) { "use existing $GitExe" } else { 'install Git for Windows (current user only)' }))
    Write-Info "Python environment:  $EnvName"
    if (-not (Confirm-Choice '    Continue? [Y/n]' $true)) { Write-Info 'Cancelled; nothing was changed.'; return 0 }

    # From here on, everything created is recorded first.
    $script:RecordPath = Get-RecordPath $Target
    $script:Record = [ordered]@{
        version   = 1
        target    = $Target
        mode      = $Mode
        envName   = $EnvName
        envPrefix = $null
        python    = $null
        editor    = 'own'
        status    = 'installing'
        created   = (Get-Date).ToString('s')
        source    = "$RepoUrl ($Branch)"
        items     = (New-Object System.Collections.ArrayList)
    }
    Save-Record
    Write-Info "Install record: $($script:RecordPath)"

    if (-not (Test-Path $InstallPath)) {
        Add-RecordItem @{ type = 'folder'; path = $InstallPath }
        New-Item -ItemType Directory -Path $InstallPath | Out-Null
    }

    # --- 2. Miniforge
    Write-Step 'Python (Miniforge)'
    if ($Miniforge) {
        Write-Info "Found Miniforge at $Miniforge"
    } else {
        $Miniforge = Join-Path $env:USERPROFILE 'Miniforge3'
        if (Test-Path $Miniforge) { throw "$Miniforge exists but does not contain a working Miniforge; remove it or install Miniforge manually." }
        $exe = Save-Download 'https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Windows-x86_64.exe' 'Miniforge3-Windows-x86_64.exe'
        Write-Info "Installing Miniforge to $Miniforge (a few minutes)..."
        Add-RecordItem @{ type = 'miniforge'; path = $Miniforge }
        $proc = Start-Process -FilePath $exe -ArgumentList "/InstallationType=JustMe /RegisterPython=0 /AddToPath=0 /S /D=$Miniforge" -Wait -PassThru
        Remove-Item -Force $exe -ErrorAction SilentlyContinue
        if ($proc.ExitCode -ne 0 -or -not (Test-Path (Join-Path $Miniforge 'Scripts\conda.exe'))) { throw "Miniforge installation failed (exit code $($proc.ExitCode))." }
        Write-Info 'Miniforge installed.'
    }
    $Conda = Join-Path $Miniforge 'Scripts\conda.exe'
    Test-Fail 'miniforge'

    # --- 3. Git
    Write-Step 'Git'
    if ($GitExe) {
        Write-Info "Found Git at $GitExe"
    } else {
        $rel = Invoke-RestMethod -Uri 'https://api.github.com/repos/git-for-windows/git/releases/latest' -UseBasicParsing
        $asset = $rel.assets | Where-Object { $_.name -match '^Git-[\d.]+-64-bit\.exe$' } | Select-Object -First 1
        if (-not $asset) { throw 'Could not find the Git for Windows installer download.' }
        $exe = Save-Download $asset.browser_download_url $asset.name
        Write-Info 'Installing Git for Windows for the current user...'
        Add-RecordItem @{ type = 'git'; path = (Join-Path $env:LOCALAPPDATA 'Programs\Git') }
        $proc = Start-Process -FilePath $exe -ArgumentList '/VERYSILENT /NORESTART /NOCANCEL /SP- /SUPPRESSMSGBOXES /CURRENTUSER' -Wait -PassThru
        Remove-Item -Force $exe -ErrorAction SilentlyContinue
        $GitExe = Find-Git
        if ($proc.ExitCode -ne 0 -or -not $GitExe) { throw "Git installation failed (exit code $($proc.ExitCode))." }
        $env:Path = (Split-Path $GitExe) + ';' + $env:Path
        Write-Info "Git installed: $GitExe"
    }
    Test-Fail 'git'

    # --- 4. Python environment
    Write-Step "Python environment '$EnvName'"
    $EnvDir = Join-Path $Miniforge "envs\$EnvName"
    $Python = Join-Path $EnvDir 'python.exe'
    $script:Record.envPrefix = $EnvDir
    $script:Record.python = $Python
    Save-Record
    if (Test-Path $Python) {
        Write-Info "Environment already exists; reusing it ($EnvDir)."
    } else {
        Write-Info 'Creating environment (a few minutes)...'
        Add-RecordItem @{ type = 'conda-env'; name = $EnvName; prefix = $EnvDir; conda = $Conda }
        Invoke-Native $Conda @('create', '-y', '-n', $EnvName, '--override-channels', '-c', 'conda-forge', "python=$PythonVersion", 'pip') 'Creating the Python environment'
    }
    Test-Fail 'env'

    # --- 5. Clone
    Write-Step 'Downloading ProxiPal'
    Add-RecordItem @{ type = 'clone'; path = $Target }
    Invoke-Native $GitExe @('clone', '--branch', $Branch, $RepoUrl, $Target) 'Cloning ProxiPal'
    Test-Fail 'clone'

    # --- 6. Setup script (mode, folders, packages, kernel)
    Write-Step 'Running ProxiPal setup'
    Add-RecordItem @{ type = 'kernel'; path = (Join-Path $env:APPDATA 'jupyter\kernels\proxipal'); python = $Python }
    $env:PYTHONUTF8 = '1'
    Push-Location $Target
    try {
        Invoke-Native $Python @('proxipal_setup.py', '--mode', $Mode, '--yes', '--install-deps') 'ProxiPal setup'
    } finally { Pop-Location }
    Test-Fail 'setup'

    # Uninstaller next to the install folder. It copies the installer to %TEMP%
    # first, because the uninstall deletes the folder the installer lives in.
    $uninstaller = Join-Path $InstallPath "Uninstall $folderName.cmd"
    Add-RecordItem @{ type = 'uninstaller'; path = $uninstaller }
    $src = "%~dp0$folderName\installer\ProxiPal_Install_Windows.cmd"
    $lines = @(
        '@echo off',
        "rem Uninstalls the ProxiPal install in the '$folderName' folder next to this file.",
        'set "PP_UNINSTALL=1"',
        "set `"PP_TARGET=%~dp0$folderName`"",
        "if not exist `"$src`" (echo The ProxiPal folder '$folderName' was not found next to this file. & pause & exit /b 1)",
        "copy /y `"$src`" `"%TEMP%\ProxiPal_Uninstall.cmd`" >nul",
        'cd /d "%TEMP%"',
        '"%TEMP%\ProxiPal_Uninstall.cmd"'
    )
    [IO.File]::WriteAllText($uninstaller, (($lines -join "`r`n") + "`r`n"), (New-Object Text.ASCIIEncoding))

    $script:Record.status = 'complete'
    Save-Record
    Write-Step 'ProxiPal is installed'
    Write-Info "Folder:              $Target"
    Write-Info "Mode:                $Mode"
    Write-Info "Python environment:  $EnvName  ($Python)"
    Write-Info "To uninstall:        double-click $uninstaller"

    # --- 7. How will you work?
    if (-not $Editor) {
        Write-Step 'How do you want to work with ProxiPal?'
        Write-Info '1 - My own editor, or Jupyter in the browser (nothing more is installed)'
        Write-Info '2 - VS Code: installs VS Code if needed and opens a ready-made ProxiPal workspace'
        $e = Read-Answer '    Choose 1 or 2 [1]' '1'
        $Editor = if ($e.Trim() -eq '2') { 'vscode' } else { 'own' }
    }
    if ($Editor -eq 'vscode') {
        if (Install-VSCodeRoute $Target $Python $Conda) { return 0 }
        Write-Info 'Continuing without VS Code.'
    }
    Write-OwnEditorHelp $Target $EnvName $EnvDir
    return 0
}

function Write-OwnEditorHelp([string]$Target, [string]$EnvName, [string]$EnvDir) {
    Write-Host ''
    Write-Info 'To start ProxiPal in Jupyter:'
    Write-Info "  1. Open 'Miniforge Prompt' from the Start menu"
    Write-Info "  2. conda activate $EnvName"
    Write-Info "  3. cd `"$Target\app\python`""
    Write-Info '  4. jupyter notebook'
    Write-Info "Or point your own editor at the Python in $EnvDir"
}

# VS Code, its extensions and the workspace. A failure here undoes only the
# VS Code items; ProxiPal stays installed.
function Install-VSCodeRoute([string]$Target, [string]$Python, [string]$Conda) {
    $script:Stage = 'vscode'
    $script:Record.status = 'vscode'
    Save-Record
    try {
        Write-Step 'VS Code'
        $code = Find-VSCode
        if ($code) {
            Write-Info "Found VS Code: $code"
        } else {
            $exe = Save-Download 'https://update.code.visualstudio.com/latest/win32-x64-user/stable' 'VSCodeUserSetup-x64.exe'
            Write-Info 'Installing VS Code for the current user...'
            Add-RecordItem @{ type = 'vscode'; path = (Join-Path $env:LOCALAPPDATA 'Programs\Microsoft VS Code') }
            $proc = Start-Process -FilePath $exe -ArgumentList '/VERYSILENT /NORESTART /SUPPRESSMSGBOXES /MERGETASKS=!runcode' -Wait -PassThru
            Remove-Item -Force $exe -ErrorAction SilentlyContinue
            $code = Find-VSCode
            if ($proc.ExitCode -ne 0 -or -not $code) { throw "VS Code installation failed (exit code $($proc.ExitCode))." }
            Write-Info "VS Code installed: $code"
        }
        Test-Fail 'vscode'

        Write-Step 'VS Code extensions'
        $before = Get-VSCodeExtensions $code
        $vsix = Join-Path $Target 'installer\vscode\proxipal-vscode.vsix'
        $wanted = @(
            @{ id = 'ms-python.python';          source = 'ms-python.python' },
            @{ id = 'ms-toolsai.jupyter';        source = 'ms-toolsai.jupyter' },
            @{ id = 'proxipal.proxipal-vscode';  source = $vsix; force = $true }
        )
        foreach ($w in $wanted) {
            if ($before -notcontains $w.id) { Add-RecordItem @{ type = 'vscode-extension'; id = $w.id; code = $code } }
            $cliArgs = @('--install-extension', $w.source)
            if ($w.force) { $cliArgs += '--force' }
            Invoke-Native $code $cliArgs "Installing the VS Code extension $($w.id)"
        }
        # Extensions those pulled in as dependencies (e.g. Jupyter renderers).
        $recorded = @($script:Record.items | Where-Object { $_.type -eq 'vscode-extension' } | ForEach-Object { $_.id })
        foreach ($x in (Get-VSCodeExtensions $code)) {
            if ($before -notcontains $x -and $recorded -notcontains $x) { Add-RecordItem @{ type = 'vscode-extension'; id = $x; code = $code } }
        }
        Test-Fail 'extensions'

        Write-Step 'ProxiPal workspace'
        # Machine-specific settings stay out of git (.vscode/settings.json is
        # ignored) and are removed with the install folder.
        $vsDir = Join-Path $Target '.vscode'
        if (-not (Test-Path $vsDir)) { New-Item -ItemType Directory -Path $vsDir | Out-Null }
        # condaPath: Miniforge is not on PATH, and VS Code's Python
        # Environments extension only finds conda environments through conda.
        $json = [ordered]@{
            'python.defaultInterpreterPath' = $Python
            'python.condaPath'              = $Conda
        } | ConvertTo-Json
        [IO.File]::WriteAllText((Join-Path $vsDir 'settings.json'), $json, (New-Object Text.UTF8Encoding $false))
        $ws = Join-Path $Target 'ProxiPal.code-workspace'
        if (-not (Test-Path $ws)) { throw "Workspace file not found: $ws" }

        $script:Record.editor = 'vscode'
        $script:Record.status = 'complete'
        Save-Record
        Write-Info "Workspace: $ws"
        Write-Info 'Double-click this file any time to open ProxiPal in VS Code.'
        if (-not $NoLaunch) {
            Write-Info 'Opening VS Code... (if asked whether you trust the authors, choose Yes)'
            Invoke-Native $code @($ws) 'Opening VS Code'
        }
        return $true
    } catch {
        Write-Host ''
        Write-Host "ERROR (VS Code setup): $($_.Exception.Message)" -ForegroundColor Red
        Write-Step 'Undoing the VS Code changes (ProxiPal stays installed)'
        Invoke-Cleanup $script:Record $script:RecordPath 'rollback' 'vscode'
        $script:Record.status = 'complete'
        Save-Record
        return $false
    } finally {
        $script:Stage = 'proxipal'
    }
}

# ---------------------------------------------------------------- uninstall

function Uninstall-ProxiPal {
    Write-Host ''
    Write-Host 'ProxiPal uninstaller' -ForegroundColor Green
    Write-Info "Log file: $LogFile"
    # Windows can't delete a folder that is this process's current directory.
    Set-Location -LiteralPath $env:TEMP
    [IO.Directory]::SetCurrentDirectory($env:TEMP)
    $records = @(Get-AllRecords)
    if ($Target) {
        $full = [IO.Path]::GetFullPath($Target).TrimEnd('\')
        $sel = $records | Where-Object { $_.Record.target -ieq $full } | Select-Object -First 1
        if (-not $sel) { throw "No install record found for $full. Only installs made by the ProxiPal installer can be uninstalled this way; otherwise delete the folder yourself." }
    } else {
        if (-not $records) { Write-Info 'No installs made by the ProxiPal installer were found.'; return 0 }
        Write-Step 'ProxiPal installs'
        for ($i = 0; $i -lt $records.Count; $i++) { Write-Info "$($i + 1) - $($records[$i].Record.target)  ($($records[$i].Record.mode) mode)" }
        $n = 0
        if (-not [int]::TryParse((Read-Answer '    Which one to uninstall? (Enter to cancel)' ''), [ref]$n) -or $n -lt 1 -or $n -gt $records.Count) {
            Write-Info 'Cancelled; nothing was changed.'; return 0
        }
        $sel = $records[$n - 1]
    }
    $r = $sel.Record

    Write-Step "Uninstall $($r.target)"
    if (Test-Path -LiteralPath $r.target) {
        Write-Warn "This permanently deletes $($r.target), including any data you added under app\ (data, samples, exports)."
        $a = if ($Yes) { 'DELETE' } else { Read-Host '    Type DELETE to confirm, or press Enter to cancel' }
        Write-Host "    (answer: $a)" -ForegroundColor DarkGray
        if ($a -cne 'DELETE') { Write-Info 'Cancelled; nothing was changed.'; return 0 }
    }
    Invoke-Cleanup $r $sel.Path 'uninstall' $null
    Write-Step 'Uninstall finished'
    return 0
}

# ---------------------------------------------------------------- main

try { Start-Transcript -Path $LogFile | Out-Null } catch { }
$exitCode = 1
try {
    if ($Uninstall) { $exitCode = Uninstall-ProxiPal } else { $exitCode = Install-ProxiPal }
} catch {
    Write-Host ''
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    if ($script:Record -and $script:Record.status -eq 'installing') {
        if (Confirm-Choice '    Remove what this installer created? [Y/n]' $true) {
            Write-Step 'Removing what this installer created'
            Invoke-Cleanup $script:Record $script:RecordPath 'rollback' $null
        } else {
            Write-Info 'Left in place. Run the installer again to clean up later.'
        }
        $script:CleanedUp = $true
    }
    Write-Host ''
    Write-Info 'You can install ProxiPal the conventional way instead (also if security'
    Write-Info 'software on your computer blocks this installer):'
    Write-Info "  $GuideUrl"
    Write-Info "Installer log: $LogFile"
    $exitCode = 1
} finally {
    # Reached on Ctrl+C too. (If the process is killed outright, the install
    # record remains and the next run of the installer offers the clean-up.)
    if ($script:Record -and -not $script:CleanedUp) {
        if ($script:Record.status -eq 'installing') {
            Invoke-Cleanup $script:Record $script:RecordPath 'rollback' $null
        } elseif ($script:Record.status -eq 'vscode') {
            Invoke-Cleanup $script:Record $script:RecordPath 'rollback' 'vscode'
            $script:Record.status = 'complete'
            Save-Record
        }
    }
    try { Stop-Transcript | Out-Null } catch { }
}
exit $exitCode
