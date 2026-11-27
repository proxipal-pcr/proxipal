"""Package installer/vscode/proxipal-vscode/ into a .vsix (no Node.js needed).

Usage:  python installer/vscode/build_vsix.py
Writes: installer/vscode/proxipal-vscode.vsix
"""
import json
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
SRC = HERE / "proxipal-vscode"
OUT = HERE / "proxipal-vscode.vsix"

pkg = json.loads((SRC / "package.json").read_text(encoding="utf-8"))

manifest = f"""<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011">
 <Metadata>
  <Identity Language="en-US" Id="{escape(pkg['name'])}" Version="{escape(pkg['version'])}" Publisher="{escape(pkg['publisher'])}"/>
  <DisplayName>{escape(pkg['displayName'])}</DisplayName>
  <Description xml:space="preserve">{escape(pkg['description'])}</Description>
  <Categories>{escape(','.join(pkg.get('categories', [])))}</Categories>
  <Properties>
   <Property Id="Microsoft.VisualStudio.Code.Engine" Value="{escape(pkg['engines']['vscode'])}"/>
  </Properties>
 </Metadata>
 <Installation><InstallationTarget Id="Microsoft.VisualStudio.Code"/></Installation>
 <Dependencies/>
 <Assets><Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true"/></Assets>
</PackageManifest>
"""

content_types = """<?xml version="1.0" encoding="utf-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension=".json" ContentType="application/json"/><Default Extension=".js" ContentType="application/javascript"/><Default Extension=".vsixmanifest" ContentType="text/xml"/></Types>
"""

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("[Content_Types].xml", content_types)
    z.writestr("extension.vsixmanifest", manifest)
    for f in sorted(SRC.iterdir()):
        if f.is_file():
            z.write(f, f"extension/{f.name}")

print(f"Wrote {OUT} ({pkg['publisher']}.{pkg['name']} {pkg['version']})")
