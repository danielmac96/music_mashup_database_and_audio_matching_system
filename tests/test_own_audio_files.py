"""Each song has audio files of its own, and nothing measured from audio it no
longer has (readme §7)."""
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

LONG = "Swedish House Mafia ft. John Martin - Don't You Worry Child"
KINDS = ("vocals", "drums", "bass", "other", "instrumental")
SECTION = {"start_sec": 0.0, "end_sec": 30.0, "label": "chorus", "confidence": 1.0}


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("MASHUP_AUDIO_ROOT", str(tmp_path / "audio"))
    monkeypatch.setenv("MASHUP_DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.setenv("MASHUP_SETTINGS_DIR", str(tmp_path / "settings"))
    import config
    import database.models as models
    import downloader.download as download
    import stems.separate as separate
    import api.jobs
    import api.workers.stages as stages
    import api.workers.reverify_worker as reverify
    for mod in (config, models, download, separate, api.jobs, stages, reverify):
        importlib.reload(mod)
    models.init_db()
    web = {}                                     # link -> what it serves

    def fetch(url, out_path, on_progress=None):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(f"{web[url]}", encoding="utf-8")
        return download._DlOutcome(out_path, [])

    def demucs(audio_path, tmp_dir, out_paths, on_progress=None, **kw):
        for kind, p in out_paths.items():
            p.write_text(f"{kind} of {audio_path.read_text(encoding='utf-8')}", encoding="utf-8")
        return dict(out_paths)
    monkeypatch.setattr(download, "_download_ytdlp", fetch)
    monkeypatch.setattr(download, "_get_duration",
                        lambda p: float(Path(p).read_text(encoding="utf-8").split()[-1]))
    monkeypatch.setattr(separate, "_run_demucs_four", demucs)
    monkeypatch.setattr(separate, "separation_devices", lambda: ["cpu"])

    def song(title, url, serves):
        web[url] = serves
        return models.upsert_song(title=title, artist="A", source_url=url)
    return SimpleNamespace(models=models, stages=stages, reverify=reverify, web=web, song=song)


def _file(env, sid, stem="full"):
    return env.models.resolve_audio_path(sid, stem).read_text(encoding="utf-8")


def _run(env, *ids):
    for sid in ids:
        env.stages.do_download(sid)
        env.stages.do_stems(sid)


def _shared(env):
    """Two songs on one set of files, as an older build left them."""
    a = env.song("Free", "https://sc/a", "free 200")
    b = env.song("free", "https://sc/b", "other 200")
    _run(env, a)
    conn = env.models.get_conn()
    raw = conn.execute("SELECT raw_path FROM songs WHERE id=?", (a,)).fetchone()[0]
    conn.execute("UPDATE songs SET raw_path=? WHERE id=?", (raw, b))
    conn.execute("INSERT INTO stems (song_id, stem_type, file_path, separator) "
                 "SELECT ?, stem_type, file_path, separator FROM stems WHERE song_id=?", (b, a))
    conn.commit()
    conn.close()
    return a, b


def test_two_uploads_with_one_cut_title_keep_their_own_audio(env):
    a = env.song(f"{LONG} (Acapella)", "https://sc/a", "acapella 200")
    b = env.song(f"{LONG} (Instrumental)", "https://sc/b", "instrumental 200")
    _run(env, a, b)
    assert (_file(env, a), _file(env, b)) == ("acapella 200", "instrumental 200")
    assert _file(env, a, "vocals") == "vocals of acapella 200"
    assert _file(env, b, "vocals") == "vocals of instrumental 200"


def test_a_file_named_before_ids_is_kept_and_not_fetched_again(env):
    sid = env.song("Free", "https://sc/a", "free 200")
    _run(env, sid)
    old = env.models.resolve_audio_path(sid, "full")
    legacy = old.with_name("Free_A.mp3")
    old.rename(legacy)
    env.models.update_song_status(sid, "downloaded", raw_path=str(legacy))
    env.web["https://sc/a"] = "fetched again 200"
    _run(env, sid)
    conn = env.models.get_conn()
    assert conn.execute("SELECT raw_path FROM songs").fetchone()[0] == str(legacy)
    conn.close()
    assert _file(env, sid) == "free 200"


def test_deleting_a_song_leaves_a_file_another_song_plays(env):
    a, b = _shared(env)
    assert env.models.delete_song(a)["files"] == []
    assert len(env.models.delete_song(b)["files"]) == 1 + len(KINDS)


def test_downloading_a_sharing_song_again_gives_it_its_own_files(env):
    a, b = _shared(env)
    _run(env, b)
    assert _file(env, a) == "free 200" and _file(env, b) == "other 200"
    assert _file(env, a, "vocals") == "vocals of free 200"
    assert _file(env, b, "vocals") == "vocals of other 200"


def _measured(env, sid, other):
    """Both engines' sections, and a judgement on allin1's."""
    from database import alignment
    m = env.models
    m.replace_sections(sid, [SECTION])
    alignment.replace_allin1_sections(sid, alignment.PIPELINE, [SECTION], db_path=m.DB_PATH)
    idx = m.get_sections(sid)[0]["section_index"]
    m.upsert_pair_feedback(sid, other, None, vocal_section=idx, inst_section=0, rating=5)


def _stale(env):
    conn = env.models.get_conn()
    try:
        return [(r["rating"], r["sections_stale"] or 0) for r in conn.execute(
            "SELECT rating, sections_stale FROM pair_feedback")]
    finally:
        conn.close()


def test_a_new_link_drops_both_engines_sections_and_keeps_the_rating(env):
    a, b = env.song("Free", "https://sc/a", "free 200"), env.song("B", "https://sc/b", "b 200")
    _run(env, a)
    _measured(env, a, b)
    files = env.models.update_song_url(a, "https://sc/new")["files"]
    assert len(files) == 1 + len(KINDS)
    assert env.models.get_sections(a) == []
    assert _stale(env) == [(5, 1)]


def test_a_preview_replaced_by_the_song_is_separated_again(env, monkeypatch):
    sid, other = env.song("Free", "https://sc/a", "x 200"), env.song("B", "https://sc/b", "b 200")
    _run(env, sid)
    mix = env.models.resolve_audio_path(sid, "full")
    mix.write_text("preview 30", encoding="utf-8")
    env.models.resolve_audio_path(sid, "vocals").write_text("vocals of preview 30")
    _measured(env, sid, other)
    env.web["https://sc/a"] = "whole song 200"
    monkeypatch.setattr(env.reverify.queue_runner, "enqueue_song", lambda *a, **k: "job")
    from api import jobs
    job = jobs.new_job("reverify")
    env.reverify.run(job, sid)
    env.stages.do_stems(sid)
    assert _file(env, sid, "vocals") == "vocals of whole song 200"
    assert env.models.get_sections(sid) == [] and _stale(env) == [(5, 1)]


def test_the_same_recording_fetched_again_keeps_sections_and_ratings(env):
    sid, other = env.song("Free", "https://sc/a", "x 200"), env.song("B", "https://sc/b", "b 200")
    _run(env, sid)
    _measured(env, sid, other)
    env.models.resolve_audio_path(sid, "full").unlink()
    env.web["https://sc/a"] = "another encode 201"
    _run(env, sid)
    assert _file(env, sid, "vocals") == "vocals of another encode 201"
    assert env.models.get_sections(sid) and _stale(env) == [(5, 0)]


def test_every_table_of_audio_measurements_is_cleared(env):
    """A table added for a song's measurements joins the list or is named here."""
    conn = env.models.get_conn()
    keyed = {t for (t,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
             if any(c[1] == "song_id" for c in conn.execute(f"PRAGMA table_info([{t}])"))}
    conn.close()
    kept = {"track_excluded", "section_lines", "crate_items", "mix_tracks", "analysis_runs",
            "feature_arrays"}                     # the last through arrays.delete_for
    assert keyed - kept == set(env.models._AUDIO_DERIVED_TABLES)
