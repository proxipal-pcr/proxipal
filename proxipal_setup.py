# -*- coding: utf-8 -*-
"""
Created on Fri Oct  3 18:00:24 2025

@author: smith.j
"""
from __future__ import annotations  # allows `Path | None` hints on Python 3.9

#!/usr/bin/env python3
"""
ProxiPal Setup Script
- Prepares app/ workspace directory structure
- Copies admin/src/ProxiPal.py into app/python/ (if missing)
- Copies admin/templates/* into app/templates/ (updates existing)
- Detects dependencies from the copied script
- Advises user on missing packages, and optionally installs them
- Registers a 'ProxiPal' Jupyter kernel for the Python running this script

Added:
- Prompts for research/dev when interactive (TTY)
- Defaults to research when non-interactive
- Research mode disables git push in this clone (pushurl + pre-push hook)
- Workspace defaults to this clone's folder (app/ lives inside the clone)
- Optional arguments for unattended use (e.g. by the ProxiPal installer):
    --mode research|dev   skip the environment prompt
    --path PATH           workspace location (default: this clone's folder)
    --install-deps        pip install requirements.txt into this Python
    --vscode-extension    install the ProxiPal VS Code extension without asking
                          (an installed older version is always updated)
    --yes                 accept defaults for any remaining prompts
  Run with no arguments for the original interactive behaviour.
"""

import os
import re
import sys
import json
import argparse
import importlib
import ast
from pathlib import Path
import shutil
import subprocess

# Emoji in the output crash on Windows when output is redirected (cp1252).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

REPO_ROOT = Path(__file__).resolve().parent

# ------------------------------
# Git Environment Mode
# ------------------------------
PRE_PUSH_HOOK = """#!/bin/sh
echo "ERROR: Push disabled in this clone (research environment)."
exit 1
"""
HOOK_SENTINEL = "Push disabled in this clone (research environment)."


def _run(cmd, cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd), check=check, text=True, capture_output=True)


def _interactive_tty() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _find_repo_root(start: Path) -> Path | None:
    """
    Walk upwards from start to find a .git directory or git worktree.
    Returns repo root path or None.
    """
    cur = start.resolve()
    for _ in range(50):
        if (cur / ".git").exists():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def _is_git_repo(repo_dir: Path) -> bool:
    p = _run(["git", "rev-parse", "--is-inside-work-tree"], cwd=repo_dir, check=False)
    return p.returncode == 0 and p.stdout.strip() == "true"


def _get_git_dir(repo_dir: Path) -> Path:
    """
    Supports normal repos and worktrees: `git rev-parse --git-dir` may be relative.
    """
    p = _run(["git", "rev-parse", "--git-dir"], cwd=repo_dir, check=True)
    git_dir = p.stdout.strip()
    gd = Path(git_dir)
    return (repo_dir / gd).resolve() if not gd.is_absolute() else gd


def _prompt_env() -> str:
    print(
        "\nEnvironment selection:\n"
        "  research    - Git push disabled. Safe for analysis, shared machines, and user data.\n"
        "  development - Git push enabled. Use only if you intend to modify and publish code.\n"
    )
    while True:
        val = input("Select environment [research/dev]: ").strip().lower()
        if val in ("research", "dev"):
            return val
        print("Invalid value. Type: research or dev.")


def _set_research_mode(repo_root: Path):
    # Blocks `git push origin ...`
    _run(["git", "config", "--local", "remote.origin.pushurl", "DISABLED"], cwd=repo_root, check=True)

    # Blocks `git push https://...` too
    git_dir = _get_git_dir(repo_root)
    hooks_dir = git_dir / "hooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)
    hook_path = hooks_dir / "pre-push"
    hook_path.write_text(PRE_PUSH_HOOK, encoding="utf-8")
    hook_path.chmod(0o755)


def _set_dev_mode(repo_root: Path):
    # Re-enable push by removing override
    _run(["git", "config", "--local", "--unset-all", "remote.origin.pushurl"], cwd=repo_root, check=False)

    # Remove proxipal pre-push hook only if it matches sentinel
    git_dir = _get_git_dir(repo_root)
    hook_path = git_dir / "hooks" / "pre-push"
    if hook_path.exists():
        try:
            txt = hook_path.read_text(encoding="utf-8", errors="ignore")
            if HOOK_SENTINEL in txt:
                hook_path.unlink()
        except OSError:
            pass


# def configure_git_mode():
#     """
#     If this script is run inside a git clone:
#       - interactive: prompt research/dev
#       - non-interactive: default to research
#     If not in a git repo: no-op.
#     """
#     repo_root = _find_repo_root(Path(__file__).parent)
#     if not repo_root:
#         return

#     if not _is_git_repo(repo_root):
#         return

#     env = _prompt_env() if _interactive_tty() else "research"

#     if env == "research":
#         _set_research_mode(repo_root)
#         print("Configured: research mode (git push disabled in this clone).")
#     else:
#         _set_dev_mode(repo_root)
#         print("Configured: development mode (git push enabled in this clone).")

def configure_git_mode(requested: str | None = None) -> str:
    """
    If this script is run inside a git clone:
      - requested ("research"/"dev", from --mode): use it without prompting
      - interactive: prompt research/dev
      - non-interactive: default to research
    If not in a git repo: returns "research" and does nothing else.
    Returns the selected environment: "research" or "dev".
    """
    repo_root = _find_repo_root(Path(__file__).parent)
    if not repo_root:
        return "research"

    if not _is_git_repo(repo_root):
        return "research"

    if requested:
        env = requested
    else:
        env = _prompt_env() if _interactive_tty() else "research"

    if env == "research":
        _set_research_mode(repo_root)
        print("Configured: research mode (git push disabled in this clone).")
    else:
        _set_dev_mode(repo_root)
        print("Configured: development mode (git push enabled in this clone).")

    return env



# ------------------------------
# Directory Structure
# ------------------------------
EXPECTED_DIRS = [
    "data",
    "exports",
    "python",
    "quality",
    "samples",
    "templates"
]


def create_structure(base_path: Path) -> Path:
    """
    Creates the required workspace directory structure
    inside 'app/' folder without overwriting or deleting existing data.
    Returns path to workspace ProxiPal.py
    """
    app_path = base_path / "app"
    print(f"\n🧱 Ensuring ProxiPal workspace at: {app_path.resolve()}")
    created, existing = [], []
    for folder in EXPECTED_DIRS:
        folder_path = app_path / folder
        if folder_path.exists():
            existing.append(folder)
        else:
            folder_path.mkdir(parents=True, exist_ok=True)
            created.append(folder)
    if created:
        print(f"✅ Created: {', '.join(created)}")
    if existing:
        print(f"ℹ️ Already present: {', '.join(existing)}")
    print("✨ Workspace is ready.")
    return app_path / "python" / "ProxiPal.py"


# ------------------------------
# Utilities
# ------------------------------
def get_imports_from_file(file_path: Path):
    """
    Parse a Python file and extract top-level imports.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=str(file_path))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.add(node.module.split(".")[0])
    return imports


def detect_external_imports(file_path: Path):
    """
    Filters imports to only include non-standard library modules.
    """
    stdlib = sys.stdlib_module_names if hasattr(sys, "stdlib_module_names") else set()
    imports = get_imports_from_file(file_path)
    external = sorted([i for i in imports if i not in stdlib])
    return external


def copy_templates(src_dir: Path, dest_dir: Path):
    """
    Copies all files from admin/templates/ into app/templates/.
    Existing files are overwritten with latest versions.
    """
    if not src_dir.exists():
        print(f"⚠️ No template source found at {src_dir}")
        return
    print(f"\n📂 Copying templates from {src_dir} to {dest_dir}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, dest_dir / item.name)
            print(f"   📄 {item.name}")
    print("✅ Templates copied successfully.")


# ------------------------------
# Dependency Checker
# ------------------------------
# Import names whose pip package name differs.
PIP_NAMES = {
    "sklearn": "scikit-learn",
    "outliers": "outlier-utils",
}

# Needed by the notebooks (widgets, Jupyter kernel) but not imported by ProxiPal.py.
NOTEBOOK_PACKAGES = ["ipywidgets", "ipykernel"]

REQUIREMENTS_FILE = REPO_ROOT / "requirements.txt"

# Jupyter kernel named in the ProxiPal notebooks' metadata, so VS Code and
# browser Jupyter select this Python automatically.
KERNEL_NAME = "proxipal"
KERNEL_DISPLAY_NAME = "ProxiPal"


def register_kernel() -> bool:
    """
    Registers (or re-points) the user-level 'ProxiPal' Jupyter kernel to the
    Python running this script. Returns True on success.
    """
    print(f"\n🧠 Registering Jupyter kernel '{KERNEL_DISPLAY_NAME}' for {sys.executable}")
    result = subprocess.run(
        [sys.executable, "-m", "ipykernel", "install", "--user",
         "--name", KERNEL_NAME, "--display-name", KERNEL_DISPLAY_NAME],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        print("⚠️ Could not register the kernel; select a kernel manually in your notebook.")
        print((result.stderr or result.stdout).strip())
        return False
    print(f"✅ {(result.stdout or '').strip() or 'Kernel registered.'}")
    return True


def check_dependencies(packages):
    """
    Checks whether required packages are installed.
    Advises user on how to install missing ones.
    Returns the list of missing import names.
    """
    print("\n🔍 Checking dependencies...\n")
    importlib.invalidate_caches()
    missing = []
    for pkg in packages:
        try:
            importlib.import_module(pkg)
            print(f"✅ {pkg} is installed")
        except ImportError:
            print(f"❌ {pkg} is missing")
            missing.append(pkg)
    if missing:
        print("\n⚠️ Missing dependencies detected:")
        for pkg in missing:
            print(f"   pip install {PIP_NAMES.get(pkg, pkg)}")
        print(f"\n💡 Or install everything at once:  pip install -r \"{REQUIREMENTS_FILE}\"")
        print("💡 Please install these before running ProxiPal.\n")
    else:
        print("\n🎉 All dependencies are installed!\n")
    return missing


def install_dependencies() -> bool:
    """
    pip-installs requirements.txt into the Python running this script.
    Returns True on success.
    """
    if not REQUIREMENTS_FILE.exists():
        print(f"⚠️ No requirements file found at {REQUIREMENTS_FILE}")
        return False
    print(f"\n📦 Installing packages from {REQUIREMENTS_FILE.name} into {sys.executable}\n")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS_FILE)]
    )
    if result.returncode != 0:
        print("\n❌ Package installation failed (see messages above).")
        return False
    print("\n✅ Packages installed.")
    return True


def _ask(question: str, default: str, assume_yes: bool) -> str:
    """input() that returns the default when --yes is set or no input is available."""
    if assume_yes:
        return default
    try:
        return input(question).strip()
    except EOFError:
        return default


# ------------------------------
# VS Code extension
# ------------------------------
# "ProxiPal for VS Code" opens the ProxiPal workspace layout (landing page,
# report, terminal with the ProxiPal Python) and collapses notebook code cells.
EXTENSION_ID = "proxipal.proxipal-vscode"
EXTENSION_VSIX = REPO_ROOT / "installer" / "vscode" / "proxipal-vscode.vsix"
EXTENSION_PACKAGE = REPO_ROOT / "installer" / "vscode" / "proxipal-vscode" / "package.json"


def find_vscode_cli() -> str | None:
    """VS Code's 'code' command, or None if VS Code isn't installed."""
    for name in ("code", "code.cmd"):
        found = shutil.which(name)
        if found:
            return found
    candidates = []
    if os.name == "nt":
        if os.environ.get("LOCALAPPDATA"):  # per-user install (the default)
            candidates.append(Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Microsoft VS Code" / "bin" / "code.cmd")
        if os.environ.get("ProgramFiles"):  # all-users install
            candidates.append(Path(os.environ["ProgramFiles"]) / "Microsoft VS Code" / "bin" / "code.cmd")
    elif sys.platform == "darwin":
        candidates.append(Path("/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code"))
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def _version_tuple(v: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v))


def installed_extension_version(code: str) -> str | None:
    result = subprocess.run([code, "--list-extensions", "--show-versions"],
                            capture_output=True, text=True, errors="replace")
    for line in result.stdout.splitlines():
        ext, _, version = line.strip().partition("@")
        if ext.lower() == EXTENSION_ID:
            return version
    return None


def setup_vscode_extension(install_requested: bool, assume_yes: bool) -> None:
    """
    Updates the ProxiPal VS Code extension if an older version is installed.
    If it isn't installed: installs it when requested (--vscode-extension),
    otherwise asks (default: no). Skipped if VS Code isn't installed.
    """
    if not EXTENSION_VSIX.exists() or not EXTENSION_PACKAGE.exists():
        return
    code = find_vscode_cli()
    if not code:
        if install_requested:
            print("\n⚠️ VS Code not found; install VS Code, then run this script again.")
        return
    latest = json.loads(EXTENSION_PACKAGE.read_text(encoding="utf-8"))["version"]
    installed = installed_extension_version(code)
    if installed and _version_tuple(installed) >= _version_tuple(latest):
        print(f"\n✅ ProxiPal VS Code extension is up to date ({installed}).")
        return
    if installed:
        print(f"\n🧩 Updating the ProxiPal VS Code extension ({installed} -> {latest})")
    else:
        if not install_requested:
            answer = _ask("\n🧩 Install the ProxiPal VS Code extension? It sets up the ProxiPal "
                          "workspace (ProxiPal.code-workspace) and collapses code cells in "
                          "notebooks. [y/N]: ", "n", assume_yes).lower()
            if answer not in ("y", "yes"):
                return
        print(f"\n🧩 Installing the ProxiPal VS Code extension ({latest})")
    result = subprocess.run([code, "--install-extension", str(EXTENSION_VSIX), "--force"],
                            capture_output=True, text=True, errors="replace")
    if result.returncode == 0:
        print("✅ Done. Open ProxiPal.code-workspace to use ProxiPal in VS Code.")
    else:
        print("⚠️ Could not install the extension:\n" + (result.stderr or result.stdout).strip())


# # ------------------------------
# # Main
# # ------------------------------
# def main():
#     print("🚀 ProxiPal Setup\n")

#     # Step 0: Configure git mode (research/dev)
#     # Interactive: prompt. Non-interactive: defaults to research.
#     configure_git_mode()

#     # Step 1: Ask user where to create workspace
#     cwd = Path.cwd()
#     answer = input(f"📁 Create or verify workspace here? ({cwd}) [Y/n]: ").strip().lower()
#     base_path = cwd if answer in ("", "y", "yes") else Path(input("Enter target path: ").strip()).expanduser().resolve()

#     # Step 2: Create directory structure (inside 'app/')
#     proxipal_file = create_structure(base_path)
#     app_path = base_path / "app"

#     # Step 3: Copy ProxiPal.py from admin/src/ if needed
#     repo_src = Path(__file__).parent / "admin" / "src" / "ProxiPal.py"
#     if not proxipal_file.exists():
#         if repo_src.exists():
#             print(f"\n📄 Copying {repo_src.name} from {repo_src.parent} to {proxipal_file.parent}")
#             shutil.copy2(repo_src, proxipal_file)
#             print("✅ ProxiPal.py copied to workspace.")
#         else:
#             print(f"\n⚠️ No source file found at {repo_src}")
#     else:
#         print(f"\nℹ️ {proxipal_file.name} already exists in workspace; leaving it unchanged.")

#     # Step 4: Copy templates
#     templates_src = Path(__file__).parent / "admin" / "templates"
#     templates_dest = app_path / "templates"
#     copy_templates(templates_src, templates_dest)

#     # Step 5: Detect dependencies
#     if proxipal_file.exists():
#         print(f"\n📄 Inspecting imports from {proxipal_file}")
#         required_packages = detect_external_imports(proxipal_file)
#         print(f"🧩 Detected external imports: {', '.join(required_packages)}")
#     else:
#         print(f"\n⚠️ Still no {proxipal_file.name}; using default dependency list.")
#         required_packages = [
#             "pandas",
#             "numpy",
#             "scipy",
#             "scikit-learn",
#             "pymannkendall",
#             "outliers",
#             "plotly",
#             "matplotlib",
#             "seaborn",
#             "rdmlpython"
#         ]

#     # Step 6: Check package availability
#     check_dependencies(required_packages)

#     # Step 7: Print next steps
#     print("✅ Setup complete.")
#     print("➡️ Next steps:")
#     print(f"   1. Navigate to: {proxipal_file.parent}")
#     print(f"   2. Run with:    python {proxipal_file.name}")

# ------------------------------
# Main
# ------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Set up a ProxiPal workspace. Run with no arguments for interactive setup."
    )
    parser.add_argument("--mode", choices=["research", "dev"],
                        help="git environment; skips the research/dev prompt")
    parser.add_argument("--path", type=Path,
                        help="workspace location (default: this clone's folder)")
    parser.add_argument("--install-deps", action="store_true",
                        help="pip install requirements.txt into the Python running this script")
    parser.add_argument("--vscode-extension", action="store_true",
                        help="install the ProxiPal VS Code extension without asking")
    parser.add_argument("--yes", action="store_true",
                        help="accept defaults for any remaining prompts")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    print("🚀 ProxiPal Setup\n")

    # Step 0: Configure git mode (research/dev)
    # --mode: use it. Interactive: prompt. Non-interactive: defaults to research.
    env = configure_git_mode(args.mode)

    # Step 1: Ask user where to create workspace
    # Default (both modes): this clone's folder, so app/ sits inside the clone.
    default_base = REPO_ROOT
    if args.path:
        base_path = args.path.expanduser().resolve()
    else:
        answer = _ask(f"📁 Create or verify workspace here? ({default_base}) [Y/n]: ", "", args.yes).lower()
        if answer in ("", "y", "yes"):
            base_path = default_base
        else:
            base_path = Path(_ask("Enter target path: ", str(default_base), args.yes)).expanduser().resolve()

    # Step 2: Create directory structure (inside 'app/')
    proxipal_file = create_structure(base_path)
    app_path = base_path / "app"

    # Step 3: Copy ProxiPal.py from admin/src/ if needed
    repo_src = Path(__file__).parent / "admin" / "src" / "ProxiPal.py"
    if not proxipal_file.exists():
        if repo_src.exists():
            print(f"\n📄 Copying {repo_src.name} from {repo_src.parent} to {proxipal_file.parent}")
            shutil.copy2(repo_src, proxipal_file)
            print("✅ ProxiPal.py copied to workspace.")
        else:
            print(f"\n⚠️ No source file found at {repo_src}")
    else:
        print(f"\nℹ️ {proxipal_file.name} already exists in workspace; leaving it unchanged.")

    # Step 4: Copy templates
    templates_src = Path(__file__).parent / "admin" / "templates"
    templates_dest = app_path / "templates"
    copy_templates(templates_src, templates_dest)

    # Step 5: Detect dependencies
    if proxipal_file.exists():
        print(f"\n📄 Inspecting imports from {proxipal_file}")
        required_packages = detect_external_imports(proxipal_file)
        print(f"🧩 Detected external imports: {', '.join(required_packages)}")
    else:
        print(f"\n⚠️ Still no {proxipal_file.name}; using default dependency list.")
        required_packages = [
            "pandas",
            "numpy",
            "scipy",
            "sklearn",
            "pymannkendall",
            "outliers",
            "plotly",
            "matplotlib",
            "seaborn",
            "rdmlpython"
        ]
    required_packages = sorted(set(required_packages) | set(NOTEBOOK_PACKAGES))

    # Step 6: Check package availability (and optionally install)
    missing = check_dependencies(required_packages)
    if missing and not args.install_deps:
        answer = _ask("📦 Install the missing packages now with pip? [y/N]: ", "n", args.yes).lower()
        args.install_deps = answer in ("y", "yes")
    install_failed = False
    if missing and args.install_deps:
        install_failed = not install_dependencies()
        missing = check_dependencies(required_packages)

    # Step 6b: Register the ProxiPal Jupyter kernel (needs ipykernel)
    if "ipykernel" not in missing:
        register_kernel()

    # Step 6c: Refresh the function index that AI assistants use (AGENTS.md)
    indexer = REPO_ROOT / "tools" / "make_function_index.py"
    if proxipal_file.exists() and indexer.exists():
        print("\n🗂️ Updating the AI function index")
        result = subprocess.run([sys.executable, str(indexer), "--source", str(proxipal_file)],
                                capture_output=True, text=True)
        print(("✅ " if result.returncode == 0 else "⚠️ ") + (result.stdout or result.stderr).strip())

    # Step 6d: ProxiPal VS Code extension (update if installed; offer otherwise)
    setup_vscode_extension(args.vscode_extension, args.yes)

    # Step 7: Print next steps
    if install_failed:
        print("⚠️ Setup finished, but package installation failed (see above).")
    elif missing:
        print("⚠️ Setup finished, but some packages are missing (see above).")
    else:
        print("✅ Setup complete.")
    print("➡️ Next steps:")
    print(f"   1. Navigate to: {proxipal_file.parent}")
    print( "   2. Start Jupyter: jupyter notebook   (or open a notebook in your editor)")
    print( "   3. In a notebook:  from ProxiPal import *")
    print(f"   VS Code: open {REPO_ROOT / 'ProxiPal.code-workspace'}")
    return 1 if (missing or install_failed) else 0



# ------------------------------
# Entrypoint
# ------------------------------
if __name__ == "__main__":
    sys.exit(main())
