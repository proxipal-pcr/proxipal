"""Write installer/SHA256SUMS.txt for the files users download or IT reviews.

Run after changing the installer or rebuilding the VS Code extension:
    python installer/make_checksums.py
"""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = [
    "ProxiPal_Install_Windows.cmd",
    "vscode/proxipal-vscode.vsix",
]

lines = []
for name in FILES:
    digest = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
    lines.append(f"{digest}  {name}")

(HERE / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
print("\n".join(lines))
