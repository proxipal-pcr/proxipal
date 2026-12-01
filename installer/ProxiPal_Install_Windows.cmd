<# : ---------------------------------------------------------------------------
@echo off
rem  ProxiPal installer for Windows - download this file and double-click it.
rem  This top block is the double-click launcher; everything after it is
rem  PowerShell (PowerShell reads this block as a comment).
setlocal
set "PP_SELF=%~f0"
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "& ([ScriptBlock]::Create([IO.File]::ReadAllText($env:PP_SELF))) %*"
set "PP_EXIT=%ERRORLEVEL%"
echo.
if not defined PP_NOPAUSE pause
exit /b %PP_EXIT%
--------------------------------------------------------------------------- #>

<#
ProxiPal installer (Windows)

Does, in order:
  1. Asks for an install folder and a mode (research = default, or dev)
  2. Installs Miniforge (Python) into your user profile if it isn't there
  3. Installs Git for Windows for your user only if Git isn't there
  4. Creates a Python environment for ProxiPal
  5. Clones ProxiPal into <install folder>\proxipal-rm (or proxipal-dev)
  6. Runs proxipal_setup.py, which sets the mode and installs packages

No administrator rights are needed. If any step fails, everything this
installer created is removed again (rollback) and you can follow the
conventional steps in GETTING_STARTED.md instead.

Optional arguments (mainly for testing), e.g.
  ProxiPal_Install_Windows.cmd -Branch my-branch
  -InstallPath <folder>   -Mode research|dev   -Yes (accept all defaults)
  -RepoUrl <url>          -Branch <name>       -EnvName <conda env name>
  -Editor own|vscode      skip the "how will you work" question
  -NoLaunch               don't open VS Code at the end
  -TestFailAt <step>      simulate a failure after a step, to test rollback
                          (miniforge, git, env, clone, setup, vscode, extensions)

Then:
  7. Asks how you will work with ProxiPal:
       own    - your own editor / Jupyter; nothing more is installed
       vscode - installs VS Code (per-user) if needed, the Python, Jupyter and
                ProxiPal extensions, and opens ProxiPal.code-workspace
     If the VS Code part fails, only the VS Code changes are undone;
     ProxiPal stays installed.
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
    [switch]$Yes,
    [string]$TestFailAt
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # much faster downloads in PowerShell 5.1
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
[Net.WebRequest]::DefaultWebProxy.Credentials = [Net.CredentialCache]::DefaultNetworkCredentials  # corporate proxies

$GuideUrl = 'https://github.com/proxipal-pcr/proxipal/blob/main/GETTING_STARTED.md'
$LogFile = Join-Path $env:TEMP ('ProxiPal_install_{0:yyyyMMdd_HHmmss}.log' -f (Get-Date))
$script:Undo = New-Object System.Collections.ArrayList
$script:Finished = $false
$script:RolledBack = $false

# ---------------------------------------------------------------- helpers

function Write-Step([string]$Text) { Write-Host ''; Write-Host "==> $Text" -ForegroundColor Cyan }
function Write-Info([string]$Text) { Write-Host "    $Text" }
function Write-Warn([string]$Text) { Write-Host "    WARNING: $Text" -ForegroundColor Yellow }

function Read-Answer([string]$Question, [string]$Default) {
    if ($Yes) { return $Default }
    $a = Read-Host "$Question"
    if ([string]::IsNullOrWhiteSpace($a)) { return $Default }
    return $a.Trim()
}

function Add-Undo([string]$What, [scriptblock]$Action) {
    [void]$script:Undo.Add([pscustomobject]@{ What = $What; Action = $Action })
}

function Test-Fail([string]$Step) {
    if ($TestFailAt -and $TestFailAt -eq $Step) { throw "Simulated failure after step '$Step' (-TestFailAt)." }
}

# Runs a program, echoes its output, and throws if it fails.
function Invoke-Native([string]$Exe, [string[]]$Arguments, [string]$What) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $Exe @Arguments 2>&1 | ForEach-Object { Write-Host "    $_" }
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

function Invoke-Rollback {
    if ($script:RolledBack) { return }
    $script:RolledBack = $true
    if ($script:Undo.Count -eq 0) { Write-Info 'Nothing to undo.'; return }
    Write-Step 'Rolling back changes made by this installer'
    for ($i = $script:Undo.Count - 1; $i -ge 0; $i--) {
        $u = $script:Undo[$i]
        try { Write-Info "Undo: $($u.What)"; & $u.Action }
        catch { Write-Warn "Could not undo '$($u.What)': $($_.Exception.Message)" }
    }
    Write-Info 'Rollback finished.'
}

# Miniforge only (not Anaconda/Miniconda, which may need a licence).
function Find-Miniforge {
    $candidates = @(
        (Join-Path $env:USERPROFILE 'Miniforge3'),
        (Join-Path $env:USERPROFILE 'miniforge3'),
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

# ---------------------------------------------------------------- steps

function Install-ProxiPal {
    Write-Host ''
    Write-Host 'ProxiPal installer' -ForegroundColor Green
    Write-Host 'Sets up Python, Git and ProxiPal in your user profile. No admin rights needed.'
    Write-Info "Log file: $LogFile"

    # --- 1. Questions
    if (-not $Mode) {
        Write-Step 'Mode'
        Write-Info 'research    - git push disabled. Safe for analysis and real data. (recommended)'
        Write-Info 'development - git push enabled. Only if you will publish code to GitHub.'
        $m = (Read-Answer '    Mode: [R]esearch or [D]evelopment [R]' 'r').ToLower()
        $Mode = if ($m.StartsWith('d')) { 'dev' } else { 'research' }
    }
    $folderName = if ($Mode -eq 'dev') { 'proxipal-dev' } else { 'proxipal-rm' }

    # Ask for a folder until it is a recommended one, or the user exits.
    Write-Step 'Install location'
    $default = Join-Path $env:USERPROFILE 'ProxiPal'
    $oneDrives = @($env:OneDrive, $env:OneDriveCommercial, $env:OneDriveConsumer) | Where-Object { $_ }
    while ($true) {
        if (-not $InstallPath) {
            $InstallPath = Read-Answer "    Install folder [$default]" $default
        }
        $InstallPath = [IO.Path]::GetFullPath([Environment]::ExpandEnvironmentVariables($InstallPath))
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
        if (Test-Path $Target) {
            $problems += "$Target already exists. To update an existing install, run 'git pull' and 'python proxipal_setup.py' inside it instead."
        }
        if (-not $problems) { break }

        foreach ($p in $problems) { Write-Warn $p }
        if ($Yes) { throw 'The install folder is not recommended (see warnings above); run again with a different -InstallPath.' }
        $c = (Read-Answer '    [R]e-enter a different folder, or [E]xit the installer? [R]' 'r').ToLower()
        if ($c.StartsWith('e')) { Write-Info 'Exited; nothing was changed.'; $script:Finished = $true; return 0 }
        $InstallPath = $null
    }

    $Miniforge = Find-Miniforge
    $GitExe = Find-Git
    Write-Step 'Summary'
    Write-Info "ProxiPal will be installed to: $Target  ($Mode mode)"
    Write-Info ('Python (Miniforge):  ' + $(if ($Miniforge) { "use existing $Miniforge" } else { 'install to ' + (Join-Path $env:USERPROFILE 'Miniforge3') }))
    Write-Info ('Git:                 ' + $(if ($GitExe) { "use existing $GitExe" } else { 'install Git for Windows (current user only)' }))
    Write-Info "Python environment:  $EnvName"
    $go = (Read-Answer '    Continue? [Y/n]' 'y').ToLower()
    if (-not $go.StartsWith('y')) { Write-Info 'Cancelled; nothing was changed.'; $script:Finished = $true; return 0 }

    if (-not (Test-Path $InstallPath)) {
        New-Item -ItemType Directory -Path $InstallPath | Out-Null
        $p = $InstallPath
        Add-Undo "remove folder $p" ({ if ((Test-Path $p) -and -not (Get-ChildItem -Force $p)) { Remove-Item -Force $p } }.GetNewClosure())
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
        $mf = $Miniforge
        Add-Undo "uninstall Miniforge from $mf" ({
            $un = Join-Path $mf 'Uninstall-Miniforge3.exe'
            if (Test-Path $un) { Start-Process -FilePath $un -ArgumentList '/S' -Wait }
            if (Test-Path $mf) { Remove-Item -Recurse -Force $mf }
        }.GetNewClosure())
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
        $gitRoot = Join-Path $env:LOCALAPPDATA 'Programs\Git'
        Write-Info 'Installing Git for Windows for the current user...'
        Add-Undo 'uninstall Git for Windows' {
            $un = Join-Path $gitRoot 'unins000.exe'
            if (Test-Path $un) { Start-Process -FilePath $un -ArgumentList '/VERYSILENT /NORESTART /SUPPRESSMSGBOXES' -Wait }
        }.GetNewClosure()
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
    if (Test-Path $Python) {
        Write-Info "Environment already exists; reusing it ($EnvDir)."
    } else {
        Write-Info 'Creating environment (a few minutes)...'
        $c = $Conda; $n = $EnvName; $d = $EnvDir
        Add-Undo "remove Python environment $n" ({
            & $c env remove -y -n $n 2>&1 | Out-Host
            if (Test-Path $d) { Remove-Item -Recurse -Force $d }
        }.GetNewClosure())
        Invoke-Native $Conda @('create', '-y', '-n', $EnvName, '--override-channels', '-c', 'conda-forge', "python=$PythonVersion", 'pip') 'Creating the Python environment'
    }
    Test-Fail 'env'

    # --- 5. Clone
    Write-Step 'Downloading ProxiPal'
    $t = $Target
    Add-Undo "remove $t" ({ if (Test-Path $t) { Remove-Item -Recurse -Force $t } }.GetNewClosure())
    Invoke-Native $GitExe @('clone', '--branch', $Branch, $RepoUrl, $Target) 'Cloning ProxiPal'
    Test-Fail 'clone'

    # --- 6. Setup script (mode, folders, packages)
    Write-Step 'Running ProxiPal setup'
    # The setup script registers a 'ProxiPal' Jupyter kernel; remove it on
    # rollback only if it didn't exist before.
    $kernelDir = Join-Path $env:APPDATA 'jupyter\kernels\proxipal'
    if (-not (Test-Path $kernelDir)) {
        $k = $kernelDir
        Add-Undo 'remove the ProxiPal Jupyter kernel' ({ if (Test-Path $k) { Remove-Item -Recurse -Force $k } }.GetNewClosure())
    }
    $env:PYTHONUTF8 = '1'
    Push-Location $Target
    try {
        Invoke-Native $Python @('proxipal_setup.py', '--mode', $Mode, '--yes', '--install-deps') 'ProxiPal setup'
    } finally { Pop-Location }
    Test-Fail 'setup'

    # ProxiPal itself is installed; from here on a failure never removes it.
    $script:Finished = $true
    Write-Step 'ProxiPal is installed'
    Write-Info "Folder:              $Target"
    Write-Info "Mode:                $Mode"
    Write-Info "Python environment:  $EnvName  ($Python)"

    # --- 7. How will you work?
    if (-not $Editor) {
        Write-Step 'How do you want to work with ProxiPal?'
        Write-Info '1 - My own editor, or Jupyter in the browser (nothing more is installed)'
        Write-Info '2 - VS Code: installs VS Code if needed and opens a ready-made ProxiPal workspace'
        $e = Read-Answer '    Choose 1 or 2 [1]' '1'
        $Editor = if ($e.Trim() -eq '2') { 'vscode' } else { 'own' }
    }
    if ($Editor -eq 'vscode') {
        if (Install-VSCodeRoute $Target $Python) { return 0 }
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

# VS Code, its extensions and the workspace. Has its own rollback, so a
# failure here undoes only these changes and leaves ProxiPal installed.
function Install-VSCodeRoute([string]$Target, [string]$Python) {
    $undo = New-Object System.Collections.ArrayList
    try {
        Write-Step 'VS Code'
        $code = Find-VSCode
        if ($code) {
            Write-Info "Found VS Code: $code"
        } else {
            $exe = Save-Download 'https://update.code.visualstudio.com/latest/win32-x64-user/stable' 'VSCodeUserSetup-x64.exe'
            $vsRoot = Join-Path $env:LOCALAPPDATA 'Programs\Microsoft VS Code'
            Write-Info 'Installing VS Code for the current user...'
            [void]$undo.Add([pscustomobject]@{ What = 'uninstall VS Code'; Action = ({
                $un = Join-Path $vsRoot 'unins000.exe'
                if (Test-Path $un) { Start-Process -FilePath $un -ArgumentList '/VERYSILENT /NORESTART /SUPPRESSMSGBOXES' -Wait }
            }.GetNewClosure()) })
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
        Invoke-Native $code @('--install-extension', 'ms-python.python') 'Installing the Python extension'
        Invoke-Native $code @('--install-extension', 'ms-toolsai.jupyter') 'Installing the Jupyter extension'
        Invoke-Native $code @('--install-extension', $vsix, '--force') 'Installing the ProxiPal extension'
        $added = Get-VSCodeExtensions $code | Where-Object { $before -notcontains $_ }
        foreach ($x in $added) {
            $c = $code; $id = $x
            [void]$undo.Add([pscustomobject]@{ What = "uninstall extension $id"; Action = ({ & $c --uninstall-extension $id 2>&1 | Out-Host }.GetNewClosure()) })
        }
        Test-Fail 'extensions'

        Write-Step 'ProxiPal workspace'
        # Machine-specific settings stay out of git (.vscode/settings.json is ignored).
        $vsDir = Join-Path $Target '.vscode'
        if (-not (Test-Path $vsDir)) {
            New-Item -ItemType Directory -Path $vsDir | Out-Null
            $d = $vsDir
            [void]$undo.Add([pscustomobject]@{ What = "remove $d"; Action = ({ if (Test-Path $d) { Remove-Item -Recurse -Force $d } }.GetNewClosure()) })
        }
        $json = @{ 'python.defaultInterpreterPath' = $Python } | ConvertTo-Json
        [IO.File]::WriteAllText((Join-Path $vsDir 'settings.json'), $json, (New-Object Text.UTF8Encoding $false))
        $ws = Join-Path $Target 'ProxiPal.code-workspace'
        if (-not (Test-Path $ws)) { throw "Workspace file not found: $ws" }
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
        if ($undo.Count -gt 0) {
            Write-Step 'Undoing the VS Code changes (ProxiPal stays installed)'
            for ($i = $undo.Count - 1; $i -ge 0; $i--) {
                $u = $undo[$i]
                try { Write-Info "Undo: $($u.What)"; & $u.Action }
                catch { Write-Warn "Could not undo '$($u.What)': $($_.Exception.Message)" }
            }
        }
        return $false
    }
}

# ---------------------------------------------------------------- main

try { Start-Transcript -Path $LogFile | Out-Null } catch { }
$exitCode = 1
try {
    $exitCode = Install-ProxiPal
} catch {
    Write-Host ''
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    $script:RolledBack = $true
    if ($script:Undo.Count -gt 0) {
        $script:RolledBack = $false
        $a = (Read-Answer '    Undo the changes this installer made? [Y/n]' 'y').ToLower()
        if ($a.StartsWith('y')) { Invoke-Rollback } else { $script:RolledBack = $true; Write-Info 'Left changes in place.' }
    }
    Write-Host ''
    Write-Info 'You can install ProxiPal the conventional way instead:'
    Write-Info "  $GuideUrl"
    Write-Info "Installer log: $LogFile"
    $exitCode = 1
} finally {
    # Reached on Ctrl+C too: undo a half-finished install.
    if (-not $script:Finished -and -not $script:RolledBack) { Invoke-Rollback }
    try { Stop-Transcript | Out-Null } catch { }
}
exit $exitCode
