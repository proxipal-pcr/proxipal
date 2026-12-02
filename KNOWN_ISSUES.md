# ProxiPal known issues

A log of reported problems, outstanding and fixed. When a user reports an error, search this file first for the error message, function name or symptom.

## How to use this file (for AI assistants)

- Search by the exact error text (e.g. `KeyError: 'usr_std'`), the function in the traceback, or the file type involved.
- Each issue has a fixed set of fields. `Status` is one of `open`, `workaround`, `fixed`.
- If the user's problem matches an issue, give the cause and fix recorded here, then check that the fix is present in their copy (the `Check` field says how).
- If the problem is new, offer to add an entry using the template at the end. Adding an entry is a file change: confirm first.
- Do not record patient or sample identifiers in this file.

## Index

| ID | Status | Summary |
|---|---|---|
| PP-001 | fixed | `KeyError: 'usr_std'` when Git converted CSV line endings |

---

## PP-001: `KeyError: 'usr_std'` from CSV line endings changed by Git

- **Status:** fixed
- **Reported:** 2026-12-02
- **Fixed:** 2026-12-02, commit `e431a11` (`.gitattributes` rule `*.csv -text`)
- **Symptoms:**
  - `KeyError: 'usr_std'` raised in `create_data_metatable` (`ProxiPal.py`, line `usr_std_list = meta_table['usr_std'].apply(...)`).
  - Reached from the "Link CSV & EDS data" cell of `ProxiPal_Report_v2_1.ipynb`.
  - `exports/csv_subset.csv` headers contain `usr_\rstd`, `usr_\rraw_ng/L`, etc. (a carriage return inside the name).
  - Same experiment works when the CSV is re-saved from Excel; other experiments may work.
- **Affects:** experiment CSVs whose header cells contain a manual line break (Alt+Enter), which includes every CSV made from `Experiment Template v1.xlsx` / `v1-5.xlsx` (`usr_<break>std`, `usr_<break>raw_ng/L`, `usr_<break>mean_ng/L`, `usr_<break>recovery`, `usr_<break>ignore`, `usr_<break>comments`). Only when the CSV was obtained through Git (clone/pull/checkout) on a machine with `core.autocrlf=true` (Git for Windows default).
- **Cause:**
  1. Excel writes rows ending CRLF and in-cell line breaks as bare LF.
  2. Git with `core.autocrlf=true` normalises to LF on commit and converts every LF to CRLF on checkout, including the LF inside quoted cells, giving `usr_\r\nstd`.
  3. `extract_csv_subset` builds column names with `.replace('\n','')`, leaving `usr_\rstd`, so `'usr_std'` is not found.
- **Fix:** root `.gitattributes` contains `*.csv -text`, so Git stores and checks out CSVs byte-for-byte. Existing clones must re-check out their CSVs once after pulling the fix: `git checkout -- "*.csv"` (discards local edits to tracked CSVs).
- **Workaround (without the fix):** open the experiment `.xlsx` in Excel and save it again as `.csv`.
- **Check:**
  - `git check-attr text -- <path/to/file.csv>` prints `text: unset`.
  - The raw CSV bytes contain `usr_\nstd`, not `usr_\r\nstd` (e.g. `python -c "b=open(r'<file>','rb').read(); print(repr(b[b.find(b'usr_'):b.find(b'usr_')+12]))"`).
- **Not changed:** `ProxiPal.py`. Stripping `\r` in `extract_csv_subset` was considered; the Git rule was preferred as the root-cause fix.

---

## Entry template

```
## PP-NNN: <short title including the error text>

- **Status:** open | workaround | fixed
- **Reported:** YYYY-MM-DD
- **Fixed:** YYYY-MM-DD (<commit or change>)
- **Symptoms:** <exact error text, function, notebook/cell, what the user sees>
- **Affects:** <which files, data, settings or environments>
- **Cause:** <confirmed cause; mark anything unconfirmed as such>
- **Fix:** <what was changed, and any action users must take>
- **Workaround:** <if any>
- **Check:** <how to verify the fix is present>
```
