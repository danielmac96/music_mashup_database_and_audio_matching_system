"""How raw search hits are ranked into the best playable link
(ingest/soundcloud._rank_search_entries). No network."""
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ingest.soundcloud import _rank_search_entries  # noqa: E402


def _best_search_match(artist, title, entries):
    ranked = _rank_search_entries(artist, title, entries)
    return ranked[0] if ranked else None


def test_best_match_prefers_full_track_over_preview():
    # A 30s Go+ snippet must never beat the full upload of the same title.
    entries = [
        {"title": "Stronger", "webpage_url": "https://soundcloud.com/kw/stronger-1",
         "uploader": "Kanye West", "duration": 30.0, "url": "api://x"},
        {"title": "Stronger", "webpage_url": "https://soundcloud.com/kw/stronger",
         "uploader": "Kanye West", "duration": 312.0, "url": "api://y"},
    ]
    best = _best_search_match("Kanye West", "Stronger", entries)
    assert best["url"] == "https://soundcloud.com/kw/stronger"
    assert best["duration_secs"] == 312.0


def test_best_match_prefers_soundcloud_webpage_url():
    # SoundCloud flat 'url' is an api.soundcloud.com endpoint; the public page is
    # 'webpage_url' — the resolver must record the shareable one.
    entries = [{"title": "Levels", "webpage_url": "https://soundcloud.com/avicii/levels",
                "uploader": "Avicii", "duration": 200.0,
                "url": "https://api.soundcloud.com/tracks/soundcloud%3Atracks%3A1"}]
    best = _best_search_match("Avicii", "Levels", entries)
    assert best["url"] == "https://soundcloud.com/avicii/levels"


def test_best_match_youtube_falls_back_to_url():
    # YouTube flat entries have webpage_url=None; the clean watch URL is in 'url'.
    entries = [{"title": "Avicii - Levels", "url": "https://www.youtube.com/watch?v=_ovdm2yX4MA",
                "channel": "Avicii", "duration": 203}]
    best = _best_search_match("Avicii", "Levels", entries)
    assert best["url"] == "https://www.youtube.com/watch?v=_ovdm2yX4MA"


def test_best_match_ranks_correct_title_above_noise():
    entries = [
        {"title": "Totally Different Song", "webpage_url": "u://a", "uploader": "X", "duration": 200},
        {"title": "The Middle", "webpage_url": "u://b", "uploader": "Zedd, Maren Morris & Grey", "duration": 184},
    ]
    best = _best_search_match("Zedd & Grey", "The Middle", entries)
    assert best["url"] == "u://b"


def test_best_match_empty_returns_none():
    assert _best_search_match("A", "B", []) is None
