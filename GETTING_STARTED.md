# 🚀 Getting Started with ProxiPal

ProxiPal separates **research execution** from **code development**.  
This guide explains how to set up your environment safely and how to choose the correct operating mode.

---

## ⚡ Quick install (Windows)

Instead of steps 1–3 below, you can let the installer do everything:

1. Right-click this link and choose **Save link as…**: [`ProxiPal_Install_Windows.cmd`](https://raw.githubusercontent.com/proxipal-pcr/proxipal/main/installer/ProxiPal_Install_Windows.cmd).
   Or open [`installer/ProxiPal_Install_Windows.cmd`](installer/ProxiPal_Install_Windows.cmd) on GitHub and click the **Download raw file** button (the download arrow at the top right of the file).
   *Do not* use "Save link as…" on GitHub's normal file page: that saves the web page instead of the installer. The real file is about 35 KB; a file of several hundred KB is the web page.
2. Double-click it. If Windows shows "Windows protected your PC", click **More info → Run anyway**.
3. Choose a mode (research is the default) and an install folder. The installer warns you about folders it doesn't recommend (inside OneDrive, very long paths) and lets you continue, choose another folder, or exit.
4. Choose how you will work: your own editor / Jupyter, or VS Code (installed if needed, then opened with a ready-made ProxiPal workspace).

The installer installs Miniforge (Python) and Git for your user if they are missing, creates a `proxipal-env` Python environment, clones ProxiPal into `<install folder>\proxipal-rm` (or `proxipal-dev`), and runs the setup script. No administrator rights are needed. A log is saved in your `%TEMP%` folder.

**If something goes wrong:** the installer records everything it creates *before* creating it (in `%LOCALAPPDATA%\ProxiPal\installs`). If a step fails, it offers to remove what it created. If the installer was stopped part-way (window closed, or security software), run it again: it offers to clean up the unfinished install first.

**Security software:** some organisations' security software blocks installers like this one. If that happens, use the conventional install (steps 1–3 below) instead, or ask your IT team to review the installer (see [For IT and security reviewers](#-for-it-and-security-reviewers)).

**Uninstall:** double-click `Uninstall proxipal-rm.cmd` (or `Uninstall proxipal-dev.cmd`) next to your install. It deletes the install folder, including any data you added under `app\`, and removes the ProxiPal Python environment and Jupyter kernel unless another ProxiPal install still uses them. It asks before uninstalling Miniforge, Git or VS Code, and only offers to if the installer installed them.

---

## 📦 1. Prerequisites

Before you begin, make sure you have:

- **Python 3.9+**
- **pip**
- Recommended: a **virtual environment** (e.g. `venv` or `conda`)

Verify your installation:

```bash
python --version
pip --version
```

---

## 🧰 2. Clone the Repository

Clone the repository to any location. Naming the folder after the mode you will choose in step 3 makes clones easy to tell apart:

```bash
git clone https://github.com/proxipal-pcr/proxipal.git proxipal-rm    # research mode
# or
git clone https://github.com/proxipal-pcr/proxipal.git proxipal-dev   # development mode
cd proxipal-rm
```

After cloning, the repository contains:

```
proxipal-rm/
├── admin/              # Admin area: source, templates, notebooks, docs (Git-tracked)
├── app/                # User workspace, with demo data and the report notebook
├── proxipal_setup.py   # Setup script
├── requirements.txt    # Python dependencies
├── README.md
└── LICENSE
```

The presence of `admin/` is normal in **all clones**.

### The `admin/` folder

`admin/` is where the project admin stages files before releasing them to users in `app/`: new templates, notebooks, guides and documents, plus a backup copy of `ProxiPal.py` that the setup script restores if the one in `app/python/` is deleted.

After installing, an admin may restrict access to `admin/` using their operating system's folder permissions. In an install with a permissioned `admin/`, only the admin should run `git pull` and the setup script.

---

## ⚙️ 3. Run the Setup Script (Required)

Run the setup script:

```bash
python proxipal_setup.py
```

### Environment selection

When run interactively, the script will prompt you to select an environment:

```
research    - Git push disabled. Safe for analysis and real data.
development - Git push enabled. Intended for publishing code or notebooks.
```

If the script is run **non-interactively**, it defaults to **research mode**.

### Workspace location

The script then asks where to create or verify the workspace. The default is the clone's own folder, so `app/` sits inside the clone; press Enter to accept it.

### Options

Run with no options for the interactive behaviour above. For unattended setup:

```bash
python proxipal_setup.py --mode research --yes --install-deps
```

| Option | Effect |
|---|---|
| `--mode research` / `--mode dev` | Skip the environment prompt |
| `--path PATH` | Workspace location (default: the clone's folder) |
| `--install-deps` | `pip install -r requirements.txt` into the Python running the script |
| `--vscode-extension` | Install the ProxiPal VS Code extension without asking (see section 7) |
| `--yes` | Accept defaults for any remaining prompts |

The script also registers a Jupyter kernel called **ProxiPal** for the Python it runs with, and refreshes the function index that AI assistants use (`app/python/ProxiPal_function_index.md`).

---

## 🔐 4. Research vs Development Mode (Important)

ProxiPal is designed to support collaboration between **coding and non-coding users** by operating on a **shared, predictable directory structure**.  Any directory created by the setup script may contain arbitrary file types; ProxiPal will only read and act on files relevant to its functionality.

This structure has two important implications:

- Administrators can apply **OS-level permissions** (by user or group) to sensitive subfolders (for example, samples or restricted data).
- Users can run `git pull` and even re-run the setup script from **pre-existing, populated directories** to stay up to date with the code without disturbing their data.

Because the repository includes **demo data and sample folders** (e.g. under `data/` and `samples/`), cloning the repository may reset folder permissions.  
If permissions are important in your environment, they should be reinstated after cloning.

The **mode you select during setup** determines how safe the clone is with respect to publishing content to GitHub and is therefore critical.

---

### Research mode (default, recommended)

Use **research mode** when:

- Working with real or populated data directories
- Running analyses, notebooks, or pipelines
- Operating on shared machines or production data

Behavior:

- `git push` is **disabled** in this clone
- Push is blocked even if an explicit GitHub URL is used
- Prevents accidental publication of data, notebooks, or analysis artifacts in `app/`

This mode is intended for day-to-day analytical work and is safe by default.

---

### Development mode

Use **development mode** only when you intend to:

- Modify ProxiPal source code
- Add curated notebooks or code intended for the repository
- Commit and push changes upstream

Behavior:

- `git push` is enabled
- Normal Git workflows apply

⚠️ **Important warning**

Do **not** switch a populated research clone into development mode.

If a notebook or code derived from real data should be published:

**Recommended workflow**
1. Clone the repository into a **new, clean location**
2. Run the setup script and select **development**
3. Add only the intended files
4. Commit and push from that clean clone

This ensures that only approved code and artifacts enter GitHub, while real data remains local and protected.

---

## 📁 5. Workspace Layout

The runtime workspace is `app/`, inside the clone. The setup script creates any of these folders that are missing:

```
app/
├── data/        # User data (never pushed from research clones)
├── exports/     # Generated outputs
├── python/      # Runtime ProxiPal.py and notebooks
├── quality/
├── samples/
└── templates/
```

The repository ships `app/` with **demo data, samples and templates** that show how to save data and set up files.

Notes:

- `app/python/ProxiPal.py` is the **runtime copy** used by the notebooks
- If it is missing, the setup script restores it from `admin/src/ProxiPal.py`
- The setup script never overwrites an existing runtime copy
- Files under `app/` that ship with the repository are updated by `git pull`; if you have edited one, Git warns you before overwriting it

Templates in `app/templates/` are updated from `admin/templates/` **by filename** on every setup run; all other files are preserved.

---

## 📦 6. Dependencies

The setup script inspects imports, reports missing packages, and offers to install them.

To install everything yourself:

```bash
pip install -r requirements.txt
```

---

## ▶️ 7. Running ProxiPal

Typical usage is via Jupyter Notebook:

```bash
jupyter notebook
```

Then, from a notebook:

```python
from ProxiPal import *
```

The setup script registers a Jupyter kernel called **ProxiPal** for the Python it was run with, and the ProxiPal notebooks select it automatically. If a notebook reports that the kernel is missing, re-run `python proxipal_setup.py` with the Python that has ProxiPal's packages, or choose a kernel manually.

Ensure your input data is placed under `app/data/` before execution.

### In VS Code

1. Install [VS Code](https://code.visualstudio.com/), then run the setup script and answer **y** when it offers the **ProxiPal VS Code extension** (or run it with `--vscode-extension`).
2. Open `ProxiPal.code-workspace` in the project folder (double-click it, or **File → Open Workspace from File…**). Accept VS Code's offer to install the recommended **Python** and **Jupyter** extensions, and choose **Yes, I trust the authors**.

The workspace opens the landing page (`ProxiPal_Landing_Page.ipynb`) with the report notebook behind it, a **ProxiPal** terminal in the project folder with ProxiPal's Python active, and the AI chat panel. The extension finds ProxiPal's Python through the **ProxiPal** kernel registered on your computer, so run the setup script with the Python that has ProxiPal's packages. It also collapses code cells when any notebook opens.

---

## 🔄 8. Updating ProxiPal

To update your local copy of the code and templates:

```bash
git pull origin main
python proxipal_setup.py
```

Your data and runtime files are preserved, with one exception: the setup script copies the templates in `admin/templates/` over files **with the same name** in `app/templates/`. If you have changed a template in `app/templates/`, save it under a different name first.

If you use VS Code, the setup script also updates the ProxiPal VS Code extension when a newer version has arrived.

If `git pull` stops with "Your local changes … would be overwritten", Git is protecting a file you changed that the update also changes (for example a notebook you saved with results). Save a copy of that file elsewhere, restore the original (`git checkout -- <file>`), run `git pull` again, then compare and copy back what you need.

### Shared project folders (e.g. OneDrive, network drives)

- One person (usually the admin) runs `git pull` and the setup script, ideally with syncing paused.
- Everyone else sets up only their own computer, without running the setup script in the shared folder. From the project folder, using the Python that has ProxiPal's packages:

  ```bash
  python -m ipykernel install --user --name proxipal --display-name ProxiPal
  code --install-extension installer/vscode/proxipal-vscode.vsix
  ```

  The second line is only needed for VS Code. Repeat it after updates to get a newer extension.
- The AI instructions switch on the landing page applies to everyone using the folder.

---

## 🧭 9. Operational Rules (Summary)

- Research mode is for **analysis and real data**
- Development mode is for **publishing code**
- Never enable push in a clone containing real data
- Prefer clean clones for publication
- `admin/` is always present; `app/` sits inside the clone, and research mode keeps it from being pushed

---

## 🛡️ For IT and security reviewers

The Windows installer (`installer/ProxiPal_Install_Windows.cmd`) is a plain-text script: a short batch launcher followed by PowerShell, readable in any text editor. It needs **no administrator rights** and changes nothing outside the current user's profile and the install folder the user chooses.

**Verify the file.** The SHA-256 checksum of each released installer file is in [`installer/SHA256SUMS.txt`](installer/SHA256SUMS.txt). To check a downloaded copy:

```powershell
Get-FileHash .\ProxiPal_Install_Windows.cmd -Algorithm SHA256
```

**What it downloads, and from where** (only what is missing on the computer):

| Component | Source | Installed to |
|---|---|---|
| Miniforge (Python, conda-forge) | `github.com/conda-forge/miniforge` releases | `%USERPROFILE%\Miniforge3` |
| Git for Windows | `github.com/git-for-windows/git` releases (per-user install) | `%LOCALAPPDATA%\Programs\Git` |
| ProxiPal | `github.com/proxipal-pcr/proxipal` (git clone) | the folder the user chooses |
| Python packages (`requirements.txt`) | PyPI (`pypi.org`) and conda-forge | `%USERPROFILE%\Miniforge3\envs\proxipal-env` |
| VS Code (only if the user chooses VS Code) | `update.code.visualstudio.com` (per-user installer) | `%LOCALAPPDATA%\Programs\Microsoft VS Code` |
| VS Code extensions (only if the user chooses VS Code) | VS Code Marketplace (`ms-python.python`, `ms-toolsai.jupyter`); the ProxiPal extension comes from this repository | `%USERPROFILE%\.vscode\extensions` |

**Other changes it makes:** a Jupyter kernel definition in `%APPDATA%\jupyter\kernels\proxipal`; an install record in `%LOCALAPPDATA%\ProxiPal\installs`; an `Uninstall proxipal-rm.cmd` next to the install folder; a log in `%TEMP%`. Git push is disabled in research-mode installs.

**How it runs:** double-clicking the `.cmd` starts `powershell.exe -NoProfile` and runs the PowerShell part of the same file. It does not change the execution policy, the registry (other than what the Miniforge, Git and VS Code per-user installers do themselves), the system `PATH`, or any system folder.

To allow it on managed computers, IT can allow-list the file by its SHA-256 checksum, or users can follow the conventional install (steps 1–3), which uses only Python, pip and Git directly.

---

© 2025 ProxiPal Project
