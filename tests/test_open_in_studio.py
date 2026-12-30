"""A pair opens in Studio every time: by double-click, even when the first
click moves the card, and by O wherever pairs are listed."""
from pathlib import Path

SRC = Path(__file__).parent.parent / "frontend" / "src"


def _read(rel):
    return (SRC / rel).read_text(encoding="utf-8")


def test_the_second_click_belongs_to_the_card_the_first_landed_on():
    card = _read("components/PairCard.jsx")
    click = card[card.index("const onClick = (e) =>"):]
    assert "if (!expanded) { watchSecondClick(e); onToggle?.(); return; }" in click
    watch = card[card.index("const watchSecondClick ="):card.index("const onDoubleClick")]
    # Captured on the window, before whatever slid under the pointer sees it.
    assert 'window.addEventListener("click", second, true)' in watch
    assert "e.stopPropagation();" in watch and "studioRef.current?.();" in watch
    # A click somewhere else is that click, not the second half of this one.
    assert "> SECOND_CLICK_PX) return;" in watch
    assert "SECOND_CLICK_MS)" in watch, "and only for a moment"


def test_one_double_click_opens_one_studio():
    card = _read("components/PairCard.jsx")
    dbl = card[card.index("const onDoubleClick"):]
    assert "if (opened.current) { opened.current = false; return; }" in dbl[:200]


def test_o_opens_the_pair_in_every_list():
    key = '(e.key === "o" || e.key === "O")'
    for rel, call in (("hooks/usePairDock.js", "openStudio(row)"),
                      ("components/parts/PartsDock.jsx", "openStudio(focused)"),
                      ("components/MatchFinder.jsx", "studio(c)")):
        src = _read(rel)
        assert call in src[src.index(key):][:120], rel
    assert '"qwertyu"' in _read("components/pairs/pairModel.js"), "O is not a why key"


def test_studio_and_help_name_the_ways_that_work():
    assert "⏎ on a card" not in _read("components/MixStudio.jsx")
    assert _read("components/HelpPanel.jsx").count("open in Studio") >= 3


def test_tab_goes_from_the_table_to_the_pairs():
    assert "[data-pairs-list]" in _read("components/TrackTable.jsx")
    assert "data-pairs-list tabIndex={-1}" in _read("components/PairDock.jsx")
