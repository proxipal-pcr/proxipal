"""Switch ProxiPal's AI-assistant instructions on or off.

On:  copies ai/ProxiPal_AI_instructions.md to AGENTS.md in the project root
     and writes CLAUDE.md (which imports AGENTS.md). AI tools such as Copilot
     and Claude Code read these files automatically.
Off: removes them.

Only files this switch created (they start with MARKER) are changed or
removed; an AGENTS.md or CLAUDE.md the user wrote is left alone.

Used by ProxiPal_Landing_Page.ipynb. From a terminal:
    python tools/ai_instructions.py [status|on|off]
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "ai" / "ProxiPal_AI_instructions.md"
AGENTS = ROOT / "AGENTS.md"
CLAUDE = ROOT / "CLAUDE.md"
MARKER = ("<!-- proxipal-ai-switch: created by the AI instructions switch in "
          "ProxiPal_Landing_Page.ipynb. Edit ai/ProxiPal_AI_instructions.md instead; "
          "this copy is replaced or removed by the switch. -->")

# Status values
OFF, ON, OUTDATED, FOREIGN = "off", "on", "outdated", "foreign"


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def _managed(p: Path) -> bool:
    return p.exists() and _read(p).startswith(MARKER)


def _agents_text() -> str:
    return MARKER + "\n\n" + _read(SOURCE)


def _claude_text() -> str:
    return MARKER + "\n@AGENTS.md\n"


def status() -> str:
    """off, on, outdated (on, but the source has changed), or foreign
    (an AGENTS.md this switch didn't create)."""
    if not AGENTS.exists():
        return OFF
    if not _managed(AGENTS):
        return FOREIGN
    return ON if _read(AGENTS) == _agents_text() else OUTDATED


def enable() -> str:
    """Switch on (or refresh an outdated copy). Returns the new status."""
    if status() == FOREIGN:
        raise RuntimeError("AGENTS.md in the project folder was not created by ProxiPal; "
                           "it has been left unchanged.")
    AGENTS.write_text(_agents_text(), encoding="utf-8", newline="\n")
    if not CLAUDE.exists() or _managed(CLAUDE):
        CLAUDE.write_text(_claude_text(), encoding="utf-8", newline="\n")
    return status()


def disable() -> str:
    """Switch off. Returns the new status."""
    for p in (AGENTS, CLAUDE):
        if _managed(p):
            p.unlink()
    return status()


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "status"
    try:
        if cmd == "on":
            print(enable())
        elif cmd == "off":
            print(disable())
        elif cmd == "status":
            print(status())
        else:
            print(__doc__)
            return 2
    except RuntimeError as e:
        print(e)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
