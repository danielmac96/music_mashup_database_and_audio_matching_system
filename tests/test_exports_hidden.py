"""Exports are switched off, not removed (readme §3 Studio): one switch hides
every button that writes a mashup to a file, the code behind them stays, and
the learning loop still reads the export events a library already holds."""
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
SRC = ROOT / "frontend" / "src"


def _read(rel):
    return (SRC / rel).read_text(encoding="utf-8")


def _gated(src, needle):
    """Every use of `needle` in the JSX sits inside an EXPORTS_ON && ( … )."""
    spans = []
    for m in re.finditer(r"\{EXPORTS_ON && [^(]*\(", src):
        depth, i = 1, m.end()
        while depth:
            depth += {"(": 1, ")": -1}.get(src[i], 0)
            i += 1
        spans.append((m.start(), i))
    at = [m.start() for m in re.finditer(re.escape(needle), src)]
    return bool(at) and all(any(a <= x < b for a, b in spans) for x in at)


def test_one_switch_and_it_is_off():
    assert "export const EXPORTS_ON = false;" in _read("features.js")


def test_every_export_button_is_behind_the_switch():
    studio = _read("components/MixStudio.jsx")
    for needle in ("Render ▾</button>", "<b>WAV mixdown</b>", "<b>Stems per lane</b>",
                   "<b>FL session</b>", "▶ hear export"):
        assert _gated(studio, needle), needle
    dock = _read("components/PairDock.jsx")
    for needle in ("Export ▾\n", "api.exportPairs", "⤓ FL sessions"):
        assert _gated(dock, needle), needle
    assert _gated(_read("components/overlay/OverlayPanel.jsx"), "⤓ FL export")


def test_help_does_not_send_you_to_a_hidden_button():
    text = _read("components/HelpPanel.jsx")
    for gone in ("Render ▾", "Export ▾", "FL session", "WAV"):
        assert gone not in text, gone


def test_logged_exports_still_teach_and_opening_studio_weighs_the_same():
    from database.models import PAIR_EVENTS
    from matcher.learning import BUILD_EVENTS
    assert set(BUILD_EVENTS) == {"open_studio", "render", "fl_export", "export"}
    assert set(BUILD_EVENTS) <= set(PAIR_EVENTS)
