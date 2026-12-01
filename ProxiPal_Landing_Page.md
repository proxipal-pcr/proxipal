# Welcome to ProxiPal

ProxiPal archives, analyses and reports proximity ligation assay (PLA) qPCR data: experiments, standards, samples and quality control.

## Start here

**Open the report notebook: [app/python/ProxiPal_Report_v2_1.ipynb](app/python/ProxiPal_Report_v2_1.ipynb)**

Run the cells from the top. Most steps are buttons and drop-downs; the code behind them is hidden. Click the `…` on a cell to see or edit its code.

New to ProxiPal? Try it first on the demo experiments already in `app/data/`.

## Where things go

| Folder | What it holds |
|---|---|
| [app/data/](app/data/) | Your experiment exports (instrument `.txt`/`.csv`/`.eds`/`.rdml` files and the filled-in experiment template), one folder per experiment |
| [app/samples/](app/samples/) | Sample submission sheets |
| [app/templates/](app/templates/) | Blank Excel templates to fill in: experiment plan, sample submission |
| [app/exports/](app/exports/) | Results ProxiPal writes out |
| [app/quality/](app/quality/) | Quality control records |
| [app/python/](app/python/) | The notebooks and `ProxiPal.py`, the code behind them |
| `admin/` | Files the project admin is preparing; may be restricted on your computer |

## Typical workflow

1. Copy a template from `app/templates/`, fill it in, and save it with your instrument exports in a new folder under `app/data/`.
2. In the report notebook, review the available data and choose your experiment.
3. Check the plate plan, amplification and melt curves.
4. Calculate concentrations from the standard curve, then review standards, QC samples and imprecision.
5. Link sample submissions and QC information, and export the results.

## In VS Code

- **Code cells:** collapsed when a notebook opens. Click `…` to expand one, or run **ProxiPal: Expand Code Cells** / **ProxiPal: Collapse Code Cells** from the Command Palette (Ctrl+Shift+P).
- **Terminal:** the **ProxiPal** terminal opens in this folder with ProxiPal's Python active.
- **AI chat:** the chat panel can help you explore ProxiPal; it reads [AGENTS.md](AGENTS.md) for context about this project. In your first chat it offers a choice of response style, and it asks before changing any file.
- **Kernel:** notebooks use the **ProxiPal** Python automatically (top right of a notebook).

## More help

- [GETTING_STARTED.md](GETTING_STARTED.md): installing, updating, research vs development mode
- `admin/docs/ProxiPal_Docs_v1_0.ipynb`: how ProxiPal works, in detail
- [README.md](README.md): what ProxiPal is for, and what it isn't
