"""A track nobody sings on is offered as a bed, never as the vocal (readme §5.7)."""
import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture()
def lib(tmp_path, monkeypatch):
    from scripts import synth_library
    out = tmp_path / "lib"
    synth_library.generate(out, 24, seed=5, planted=2)
    monkeypatch.setenv("MASHUP_DB_PATH", str(out / "mashup.db"))
    monkeypatch.setenv("MASHUP_DATA_DIR", str(out))
    monkeypatch.setenv("MASHUP_AUDIO_ROOT", str(out / "audio"))
    monkeypatch.setenv("MASHUP_SETTINGS_DIR", str(tmp_path / "settings"))
    import config
    importlib.reload(config)
    from database import models
    importlib.reload(models)
    from matcher import match
    importlib.reload(match)
    match.score_all_pairs()
    return models, match


def _roles(models, sid):
    conn = models.get_conn()
    try:
        return tuple(conn.execute(
            f"SELECT COUNT(*) FROM mashup_candidates WHERE {side}=? "
            "AND combo_type='vocal_over_instrumental'", (sid,)).fetchone()[0]
            for side in ("vocal_song_id", "inst_song_id"))
    finally:
        conn.close()


def _a_vocal(models):
    conn = models.get_conn()
    try:
        return conn.execute(
            "SELECT vocal_song_id FROM mashup_candidates WHERE vocal_section_idx IS NOT NULL "
            "AND vocal_song_id IN (SELECT inst_song_id FROM mashup_candidates WHERE "
            "combo_type='vocal_over_instrumental') GROUP BY 1 ORDER BY COUNT(*) DESC").fetchone()[0]
    finally:
        conn.close()


@pytest.mark.parametrize("per_track", [False, True])
@pytest.mark.parametrize("pruned", [False, True])
def test_a_track_with_no_sung_section_is_only_a_bed(lib, monkeypatch, per_track, pruned):
    models, match = lib
    sid = _a_vocal(models)
    conn = models.get_conn()
    for table in ("sections", "sections_allin1"):
        conn.execute(f"UPDATE {table} SET vocal_presence=0.02, vocal_activity=0.0, "
                     "section_class='instrumental' WHERE song_id=?", (sid,))
    conn.commit()
    conn.close()
    if pruned:
        monkeypatch.setenv("MASHUP_MAX_CANDIDATE_ROWS", "300")
    match.score_all_pairs(song_ids=[sid] if per_track else None)
    as_vocal, as_bed = _roles(models, sid)
    assert as_vocal == 0 and as_bed > 0


def test_a_track_without_sections_keeps_its_section_less_rows(lib):
    """Not cut yet is unmeasured, and unmeasured is never bad."""
    models, match = lib
    sid = _a_vocal(models)
    conn = models.get_conn()
    for table in ("sections", "sections_allin1"):
        conn.execute(f"DELETE FROM {table} WHERE song_id=?", (sid,))
    conn.commit()
    conn.close()
    match.score_all_pairs()
    assert _roles(models, sid)[0] > 0
