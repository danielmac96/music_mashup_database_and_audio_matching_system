# Mashup Engine

A local web app for building Two Friends / Big Bootie-style mashups. Paste a
SoundCloud (or YouTube) link and every track is downloaded, split into stems,
analysed and cut into sections on its own. The app then ranks which **vocal
section** of one record sits best over which **bed section** of another, lets
you judge the pairs by ear in seconds, and builds the winners in a multi-track
Studio. (Writing mashups to files — WAV, FL Studio, CSV — is switched off for
now, §3 Studio.)

**This file is the single source of documentation.** `CLAUDE.md` only imports
it. When behaviour changes, update the relevant section here in place; history
belongs in commits and pull requests, not in new doc files.

| § | Read this when you want to… |
|---|---|
| 1 | [Run it](#1-run-it) |
| 2 | [Understand the pipeline in five minutes](#2-the-pipeline-in-five-minutes) |
| 3 | [Know what each screen does](#3-using-the-app) |
| 4 | [Change a setting](#4-settings) |
| 5 | [Understand a stage's method](#5-methodology) |
| 6 | [Find a file or a table](#6-repo-map-and-data-model) |
| 7 | [Change code without breaking data](#7-load-bearing-rules--read-before-changing-code) |
| 8 | [Run the tests](#8-tests-and-ci) |
| 9 | [Pick up open work](#9-open-work) |

---

## 1. Run it

| I want to… | Do this | Open |
|---|---|---|
| **Use it** (recommended) | `docker compose up -d --build` | http://localhost:8000 |
| **Run locally** without Docker | build the frontend once, then serve | http://localhost:8000 |
| **Work on the UI** (hot reload) | API + Vite in two terminals | http://localhost:5173 |

### Docker

```bash
docker compose up -d --build   # build + run in the background
docker compose logs -f          # follow the pipeline logs
docker compose down             # stop (./data is kept)
```

The image builds the frontend and installs CPU PyTorch, Demucs, librosa,
**Essentia** (`requirements-essentia.txt`) and **allin1**
(`requirements-allin1.txt`), and serves UI and API from one process.
Everything the app writes — audio, stems, the SQLite database, model weights,
settings — lives in `./data`.

- **The image bakes the frontend in.** A code change is not visible until you
  rebuild; `pull_policy: build` makes a plain `up` rebuild. `COPY . .` builds
  the working tree, so untracked files ship too.
- **Starting a fresh library** = an empty `./data` (move the old one aside,
  e.g. to `data_old_20261120/`). `.gitignore` keeps such folders (`data_*`,
  `audio_*`, `*_old`, `old_*`, `*backup*` at the repo root), every `*.db`
  and audio files out of git, because the repo is public.
  A database made by a build older than the one-pass pipeline (schema version
  1–6) is refused with a "start a fresh library" message; it is not migrated.
- Model weights download on first use: Demucs (~400 MB), Essentia's genre/mood
  models (into `<data_dir>/essentia_models`), allin1 (into `HF_HOME`,
  `/data/huggingface`).

### Local, single process

Prerequisites: **ffmpeg + ffprobe on PATH**, **Python 3.11/3.12**, **Node 18+**.

```bash
pip install -r requirements.txt
pip install -r requirements-essentia.txt          # Linux, or a Mac with Apple Silicon (see below)
cd frontend && npm install && npm run build && cd ..
uvicorn api.server:app                            # http://localhost:8000
```

On Windows use the venv's interpreter (`.\.venv\Scripts\python.exe -m pip …`,
`… -m uvicorn api.server:app`).

- **The stack is pinned to numpy < 2** (Demucs, librosa 0.10, torch 2.5.1).
  Essentia 2.1b6.dev1389 resolves against those pins.
- **On a Mac, run natively, not in Docker**: a container cannot use the Mac's
  GPU, and Essentia has no Linux arm64 wheel, so the container cannot analyse
  either. Native needs Apple Silicon and macOS 15 or newer (Essentia's arm64
  wheel; torch 2.5.1 has none for Intel Macs).
- **On a Mac, `python scripts/setup_mac_gpu.py`** (once) adds engines that
  separate and find sections on the Mac's GPU and stay loaded between songs
  (§5.3). They live in their own environment, `<data_dir>/mac_gpu_env`, and
  allin1's four install steps are then not needed. `--remove` takes them away.
- **Essentia has no Windows wheels.** Native Windows runs the app but cannot
  analyse: every analysis fails with "The Essentia analyser is not installed",
  and the Library's dependency banner says so. Use Docker or WSL2 for
  importing tracks.
- **allin1 is optional locally.** Without it every track is cut by the
  Essentia fallback (§5.5). Installing it takes four ordered steps because its
  own metadata would move the pins — follow `requirements-allin1.txt` and the
  allin1 block in the `Dockerfile`: the requirements file (scipy held at 1.12,
  plus `mido`); madmom from a pinned git commit with `--no-deps` (the PyPI
  release does not import on Python ≥ 3.10, and that commit's declared
  `scipy>=1.13` is not real — `madmom/audio/hpss.py` needs scipy < 1.15);
  `allin1==1.1.0 --no-deps`; then `natten==0.17.3 --no-build-isolation`,
  compiled against the installed torch (0.17.x only: allin1 calls APIs removed
  after it, and 0.17.5 queries the GPU at import).

**After every `git pull`, rebuild the frontend** (`cd frontend && npm run
build`). `frontend/dist/` is gitignored; the server detects a stale bundle and
shows a "Stale UI" banner (`GET /api/health` → `frontend.stale`).

### Dev mode (hot reload)

```bash
uvicorn api.server:app --reload       # terminal 1 — API on :8000
cd frontend && npm run dev            # terminal 2 — UI on :5173, proxies /api
```

CORS allows only `http://localhost:5173` and `http://127.0.0.1:5173`.

### First run

Without Docker the **Setup Wizard** checks dependencies (`/api/health/deps`:
ffmpeg, ffprobe, yt-dlp, demucs, librosa, essentia required; allin1 and
Rubber Band optional) and asks for a library folder. Save, restart, done. The
Library warns when a required tool is missing and offers a one-click yt-dlp
upgrade when it is over 90 days old — stale yt-dlp is the #1 cause of failed
downloads.

| Symptom | Fix |
|---|---|
| UI loads, data calls fail | The backend is not running on :8000. |
| Old UI after a change | Rebuild: `npm run build`, or `docker compose up -d --build`. |
| "start a fresh library" on startup | The database predates the one-pass pipeline; point `MASHUP_DB_PATH` / `MASHUP_AUDIO_ROOT` / `MASHUP_DATA_DIR` at empty folders. |
| Every analysis fails "The Essentia analyser is not installed" | Mac or Linux: `pip install -r requirements-essentia.txt`. Windows: use Docker or WSL2. |
| Every download fails | Update yt-dlp (the Library offers it); check ffmpeg is on PATH. |
| Port in use | `--port 8001`, and update the proxy in `frontend/vite.config.js`. |

---

## 2. The pipeline in five minutes

### One track, start to finish

```
 import ──► download ──► quick ──► stems ──► analysis ──► structure ──► score ═══► allin1 ──► re-score
            (yt-dlp)    (mix only) (htdemucs  (Essentia,   (first cut:     (pairs    (refinement: its own
                                    4 stems)   per stem)    Essentia,       on the    job, backfill priority:
                                                            stored frames)  stems)    beats, downbeats, sections)
```

**Pairs first, refinement after.** A track's pipeline job ends once it has
real (stem-based) pairs: the analysis, then the Essentia cut from the stored
frames (~0.2 s, no decode), then a score. allin1 then runs as a job of its own
at backfill priority (`songs.allin1_state = 'queued'`), waits while the
import still has separations queued, and re-scores the track on its sections.
So every song in an import has usable pairs minutes after its download,
instead of waiting behind every earlier song's allin1 run.

| Stage | What it does | Code | Writes |
|---|---|---|---|
| **import** | Normalise and dedupe the link, write a `songs` row at `queued` | `api/routes/playlists.ingest_rows`, `ingest/` | `songs` |
| **download** | Anonymous SoundCloud download; a *verified* YouTube substitute when SoundCloud refuses or serves a 30 s preview | `downloader/download.py`, `stages.do_download` | `songs.raw_path`, `audio_provenance` |
| **quick** | Essentia on the full mix only, plus provisional sections: BPM, key, waveform and a first structure within seconds, and provisional pairs | `stages.do_quick` | `features` (full), `sections` (provisional), `mashup_candidates` (`scorer=provisional`) |
| **stems** | One htdemucs pass → vocals, drums, bass, other, plus the summed instrumental | `stems/separate.py`, `stages.do_stems` | `stems` (FLAC under `audio/stems/…`) |
| **analysis** | Essentia: the mix in full (rhythm, key, loudness, timbre, tags); the vocals and instrumental for loudness, timbre and per-frame chroma only — their tempo, grid and key are the mix's; the bass for its chroma; per-frame matrices kept as `.npz` sidecars; variant clustering | `stages.do_analyze`, `analysis/essentia_groups.py` | `features`, `feature_arrays`, `analysis_frames`, `feature_cache` |
| **structure** | The first cut: the Essentia novelty cut from the stored frames, then stem quality and the preview hooks on those sections. Skipped once allin1 has cut the track, so it is also the fallback when allin1 fails | `stages.do_structure`, `analysis/structure.py` | `sections`, `stems.quality`, hooks |
| **score** | This track against the library, both roles; replaces its provisional rows | `matcher/match.score_song_pairs` | `mashup_candidates` |
| **allin1** | The refinement, its own job at backfill priority: one neural pass over the four stems (one fold of the model by default) — beats, downbeats, labelled sections, vocal phrases; then quality and hooks on its sections, and a re-score | `stages.do_allin1`, `analysis/allin1_runner.py` | `allin1_analysis`, `sections_allin1`, `vocal_phrases`, `allin1_embeddings` |

A track's `status` walks `queued → downloaded → stemmed → analysed`, or stops at
an `error_*` status with `songs.last_error` and waits for **Retry**. The quick
tier, allin1 and structure never fail a track. Restarts resume from whatever
the status says is next.

After that, **Score library** (the dock's "↻ Re-score", or ⚙) rescores every
vocal × bed section pair at once — the only run that also writes
`app_prefs.last_score`, which is what the "N changed" badge compares against.

### The whole workflow

```
 1. COLLECT   Library paste bar · Discover search/browse  ─►  ingest_rows
 2. PROCESS   per track, on bounded priority queues (the table above)
 3. SCORE     Score library → every vocal section × bed section → mashup_candidates
 4. JUDGE     pair dock: loop the moment, rate 1–5, tag why, note, hide
              Parts: any vocal section × any bed section, scored live
 5. BUILD     Studio: conformed lanes, shaped and rated by ear
 6. KEEP      ★ Keepers (rated 4–5)
 7. LEARN     your verdicts (strong) + what you do with a pair (pair events, weak)
              → a ranker, retrained on its own, blended into the rule's score by
              how many verdicts it has seen (§5.8)
```

### Architecture

```
React (Vite) ──fetch /api/*──► FastAPI routers ──► database/models.py (SQLite)
     ▲                              │
     │ polls GET /api/jobs          ├─► api/jobs.py (in-memory job registry)
     │                              └─► api/queue_runner.py ──► one thread pool per stage
     │                                        │
     │                                        ▼
     │                         api/workers/pipeline_worker.py + stages.py
     │                           downloader/ · stems/ · analysis/ · matcher/ · render/
     └──── audio: GET /api/tracks/{id}/audio (HTTP 206 ranges), hook clips, mixdowns
```

- **Everything slow is a job.** Routes return a `job_id`; the UI polls
  `/api/jobs`. Jobs live in memory; durable progress is the track's `status`,
  which is why resume works without persisting jobs. A pipeline job carries a
  per-stage timeline, and `GET /api/jobs/queue` snapshots each pool and every
  waiting job's place in line with an ETA (`api/queue_eta.py`).
- **Stages are shared.** `api/workers/stages.py` `do_download / do_quick /
  do_stems / do_analyze / do_allin1 / do_structure` serve both the auto-chain
  and the per-track buttons. A semaphore keeps Demucs (and allin1, which takes
  the same gate unless `allin1_parallel` is on) to one run at a time.
- **Priority queues.** Every stage queue orders by `(priority, arrival)`: a
  button on one track, then the selected track and its likeliest partners
  (`POST /api/tracks/{id}/prefetch`), then **promising imports**, then the
  rest of an import, then bulk reprocessing. An import is promising when its
  quick tier's provisional pairs already hold likely Drop-ins with tracks
  that are separated (`api/workers/stem_priority.py`): it is separated ahead
  of the rest of its batch, in three bands by how many, so the first
  *useful* pair lands first, not just the first pair. An upload that calls
  itself an **instrumental** (its title or tags, `ingest/fit_hints.parse`)
  has no vocal to drop in, so only the pairs where it is the bed count.
- **Worker threads, with Essentia in processes beside them, on one core
  budget.** Essentia holds Python's lock while it works, so on threads
  analyses took turns; it runs in child processes instead
  (`analysis/essentia_pool.py`), handed a file and a list of steps, never the
  database. When a worker holds more than one core, one song's stems are
  measured side by side too. A child that dies is replaced and its file
  measured in the server; children are let go after five idle minutes.
  librosa and numpy release the lock and stay on threads, which share the
  decode cache. Each analysis worker
  caps its BLAS/OpenMP pools at cores ÷ workers, EffNet's TensorFlow at the
  same (`TF_NUM_INTRAOP_THREADS`), the Demucs subprocess at `DEMUCS_THREADS`
  (cores − 1), allin1's torch at `ALLIN1_THREADS` — and every one of them
  takes its threads from **one budget of exactly the machine's cores**
  (`analysis/threads.py`) while it computes: Demucs, allin1, analysis, quick,
  structure and scoring wait for their share rather than oversubscribe.
  First come, first served, so a separation is never starved by a stream of
  analyses; an idle machine still runs every analysis worker at once. The
  budget is checked at startup, and the Queue shows it with any warning.
- **Timings persist.** Every stage and step appends a row to `analysis_runs`
  (wall ms, audio length, ok/error, peak MB); `GET /api/jobs/timings`
  summarises them. A timing write never fails the stage it timed.
- **Each file is decoded once, each feature group computed once.**
  `analysis/decode.py` keeps the last few decoded signals; `analysis/frames.py`
  memoises transforms per signal; every analysis unit is a **feature group**
  (`analysis/registry.py`) cached in `feature_cache` by the hash of the audio's
  bytes (`analysis/cache.py`). Re-analysing unchanged audio re-projects stored
  results without decoding.
- **Heavy libraries import lazily**, so the API starts (and degrades with
  clear 501/502 messages) without the audio stack.
- **Frontend state lives once in `App.jsx`**: the library, ratings, groups,
  notes and the single player, passed to every screen.

---

## 3. Using the app

A left **rail** of five destinations — **Library · Discover · Find a match ·
Studio · Queue** — each a symbol and a label, then the Library's saved views and
crates, the pipeline readout, and labelled utilities (**⌘ Search** ⌘K,
**★ Keepers**, **? Help**, **⚙ Settings**, collapse; collapsed, each label is
its tooltip). One **player bar** is shared by every screen. Segments, Analysis,
Mixes and Sets are no longer tabs: Segments is the Library's **Parts** mode,
Analysis is the Library's **Columns & attributes** sheet and the analyser
status in the Queue. Mixes was removed (songs imported from a mix
stay in the Library, and the stored mix rows stay in the database), and so
were Sets (their rows were backed up to
`<data_dir>/exports/sets_backup_<UTC>.json` by migration 11, and the UI said
where once). An old link or ⌘K entry for any of them lands on its new home
(`Sidebar.RETIRED_ROUTES`; `#segments`, `#analysis`, `#mixes`,
`#sets`). **⌘K** opens a command palette, `/`
focuses search, space plays/pauses, esc steps back. **?** opens *How it
works*: a short quick start with the full walkthrough, every number on a pair
card explained, and each screen's keys.

**The look is "Night session"** (the owner's pick of three directions, Phase
3): dark only — one `:root` token set in `styles.css`, no light theme —
deep blue-slate surfaces, rose for the vocal, sky for the bed, gold for a
Drop-in (the one warm accent), periwinkle for focus and the primary action,
and a green → amber → red fit meter for the tiers; Figtree for text, IBM Plex
Mono for numbers; one radius scale (`--r-chip/ctl/card/modal/pill`) that
every border-radius reads. Every text and glyph colour meets WCAG AA on every
surface (`tests/test_visual_refresh.py`). No component writes a hex colour
(canvas code reads tokens with `theme.cssVar`). Camelot chips keep the Mixed
In Key wheel's 12 hues, lightened for the dark ground (`theme.camelotColor`).
`?styleguide` in a dev build shows every token and primitive.

**Text is never cut off.** Labels, pills, card lines and menu items wrap or
grow; the one sanctioned clip is a Library name at a narrow column, which
shows in full on hover and keyboard focus. `tests/ui/ui_check.cjs` walks 13
screens at 1280×800 and 1920×1080 and lists any other clipped text
(`tests/test_ui_overflow.py`; its `EXEMPT` list names each fallback).

### Library

**＋ Import** opens the paste bar: a playlist or track link → **Preview** →
**Save to library** (optionally as a named group, listed under Crates). The
preview checks the site is reachable first, so offline says so at once. Every
track then walks the pipeline with per-track progress; failures show a reason
and **Retry**; a row's **⋯** menu re-runs one stage, edits BPM/key, changes the
source link, adds to a crate or deletes the track.

- **Tracks | Vocal parts | Bed parts** — what the table lists (Parts below).
- A **virtualised table** of fixed two-line 44 px rows (title over artist),
  filtered and sorted in memory; columns are resizable and the widths saved.
  Columns: art, title/artist, BPM, key, energy (0–10, ranked in this library),
  genre, VOX% (sung share), Best pair (percentile), Pairs V/B, rating, status;
  more can be added, including any analysed attribute. The view (columns,
  order, widths, sort) is saved on the server.
- **The search box reads filters**: `8A 124-128 house 2015+ vox`, `8A~` (keys
  that mix with 8A), `rated` / `unrated` / `loved`. It is **one language** for
  the Library, Parts and the dock (`useLibraryFilters.parseQuery`): the pair
  words `dropin`, `strong` / `good` / `maybe` / `longshot`, `free` / `light` /
  `heavy` and `q60+` (stem quality) are read everywhere and applied where they
  mean something; where they do not, the preview says where they do. Chips add
  BPM, key, genre/style, year, plays, vocal-forward, stems, status and any
  analysed attribute. **Saved ▾** keeps filter presets. **Quotes make a
  title**: `"Free"` or `"Strong Love"` is searched as text, never read as a
  filter (`queryTokens`; the quotes stay in the box and `searchText` drops
  them before matching).
- **Columns & attributes ▾** opens every analysed attribute
  (`analysis/attributes.py`) with its coverage and a histogram inline, and
  three switches each: **Library** (a column), **Detail** (Track detail),
  **Filter** (at or above the median, or the commonest value).
- `×2?` / `÷2?` before a BPM flags a suspected half/double-time read; one click
  fixes it, then **Score library**.
- Click a row to **scope the pair dock** to it; click its title to open
  **Track detail**.

**The pair dock** (right, resizable) lists the best pairs for the selected
track — **As vocal / As bed** — or **Best in library**. Each card is one song
pair: VOX and BED lines (title, artist, style, key, BPM) and a result line
(percentile, tier, landing key and the bed's transpose, stretch, a **⤓ Drop-in**
pill, ▶, stars). When several section pairings of the two songs are stored, a
**‹ ● ○ ›** stepper switches between them. Expanding a card shows both
sections (named, but the names never rank a pair), the **recipe** (a DO row of what building it takes, a WATCH row of
what the numbers cannot promise), measured harmony, bass clash, effort, the
**slot** in words ("lands where *X*'s own vocal was, phrase starts within
40 ms", or "*X* had little vocal of its own here") with the 8- or 16-bar window worth building, and the scores.

- **Easy first** is the default order: by tier, Drop-ins first inside each
  tier, then the score (which is already fit minus effort — and, once a
  model of your taste is active, its blend, §5.8). **Scoped to a track**,
  every vocal-over-bed pair comes before the instrumental-over-instrumental
  rows of the same songs, whatever the order — the server's leading key for
  a scoped list, kept by the dock through the tier grouping
  (`why.vocalPairsFirst`).
- **? Exploring**: with a model active, one slot in eight (`explore_every`)
  is a pair the rules rate at least as highly as the page's lowest row and
  your model is least sure about — marked, and inserted beside the ranked
  rows, never in place of one. Rating it teaches the model the most.
- **Sort** has two orders: *Easy first* and *Drop-ins first*. **⤓ Drop-ins**
  narrows the whole library to Drop-in pairs (§5.7).

- Keys: `↑↓` move · `←→` step pairings · space loop · `1–5` rate and move on ·
  `⏎` expand · `O` or double-click Studio · `V`/`B` solo · `h` hide ·
  `q w e r t y u` tag **why** (for 8 s after a rating). Rating the star you already set clears the judgement. `Tab` in the track table goes straight to the pairs.
  A double-click opens the pair its first click landed on, even when that click
  opened the card and moved it (`PairCard.watchSecondClick`).
- **Tier chips** (Strong / Good / Maybe / Long-shot) come from the API's
  `confidence_tier` and narrow what is fetched. **Filters** are six, all in SQL
  across the whole library: effort, genre, tempo, energy, rated and the key the
  pair lands in. The list route (`GET /api/mashups`) still answers more orders
  and filters than the dock offers.
- The search finds pairs by title or artist; **`A + B`** finds the pairs of
  exactly those two songs, and offers **Score A + B anyway** when the gates
  kept them apart. Pair words in it (`dropin 8A~ strong free loved
  124-128`, the vocal's tempo) are previewed and pinned on ⏎ as removable filters.
- **Why this pair**: a thin bar on every card — the match terms, the section
  fit, the slot, the match with the vocal's original backing, the learned model's adjustment (`score_total −
  score_rule`) and the effort discount; the numbers are its tooltip.
- A strip under the header says when pairs are stale (`↻ Re-score · N
  changed`). **★ Keepers** (here or on the rail) lists everything you rated
  4–5 — collecting pairs is rating them.

### Library → Parts (what Segments was)

**Vocal parts** / **Bed parts** list every vocal (or bed) section of every
track in the same virtualised table and search language (`chorus 8A 124-128
16bars q60+`). **Select a part and the dock becomes its matches**: every
section on the other side, scored live (§5.12) as pair cards (pairs you hid
stay out; the header counts scored, gated and hidden), with a stretch limit,
a transpose switch and tier chips. Each
card works as it does in the pair dock: ▶ or space loops it on the one player
(bed conformed, transposed, nudged), **⏎** expands it, and it takes stars and
a note; **Open in Studio** is where the pair is shaped. Each card carries the
**Why this pair** bar, read against the weights the live rows were scored
with. Each side's filters and sort are kept between visits, like the Tracks
view. Keys in the parts dock: `↑↓`, space, `1–5`, `[ ]` (next / previous, the
loop following), `⏎`, `O` Studio, `V`/`B` solo, esc. Reached also from Track
detail's per-section **Find beds ▸ / Find vocals ▸** and ⌘K. The mode and the
selected part survive a trip to Studio.

### Queue

The pipeline in detail, opened from the rail's readout ("7 running · 271
waiting · 51 failed · clears in ~2.9 h"). Pool cards per stage (busy slots,
waiting, typical time per track, when the line clears, the bottleneck), other
jobs (Score library, bulk reprocess, exports), and one row per
track as a **timeline** of its six stages with a one-sentence summary and an
ETA. Selecting a row opens the inspector: each stage's state and time, the
full traceback of a failure, **⟳ Retry from {stage}**. Under the header, the
**analyser status**: whether Essentia and allin1 can run here, the genre and
mood models, the cache, analysed stems and embeddings; and
the **compute line**: the core budget and what each stage takes from it
(Demucs, allin1, analysis a worker, scoring), how much is in use, any
threads warning, and how many allin1 runs were skipped — no usable stem, or
too long.

### Track detail

Opened from a row's title; the dock stays. A hero (▶ loops the track's hook),
a stat strip (BPM, key with confidence, energy, LUFS, vocal share, genre and
Discogs styles, moods, best pair, partners), the **structure canvas** (bar
ruler, section blocks, vocal and bed waveforms, energy, a key band — click a
section to loop it), the **section table** (with each section's own BPM, key,
sung range and your typed lyric **line**), the **overlay** (below), and five
folding groups:
attributes, stems & quality, **source & provenance** (where the audio came
from; **Wrong audio?** lists verified YouTube alternatives; **✓ Sounds right**
confirms a substitute), partners, and actions.

**Try a vocal over this** (a bed) / **Try over a bed** (a vocal) — the
ghost-slot overlay: one song's vocal sitting in another's bed, aligned to bars,
before Studio. The picker lists this track's ranked partners on the other side
(the dock's listing, Drop-ins first, with a search); the canvas, on the BED's
timeline, shows the bed's structure and instrumental, the bed's **original
vocal** dimmed as a ghost with its phrase starts dashed, the incoming vocal in
the vocal colour with its phrase starts (and pickups) solid, and a per-bar fit
band (green / amber / red: the bar lines' error, the two bars' harmony, a bass
clash; grey unmeasured). **Drag the vocal** (or `⇧←` `⇧→`) to land it on another
bed bar — it snaps to the bed's downbeats, and the score, tier, Drop-in and band
follow, because every landing was priced by the scorer (§5.7); a landing the
library run would not store says **gated** and why. `[` `]` or the Phrase menu
hang it off another of its phrases. Click a bar to audition from there. With
the panel focused: space plays the bed and the conformed vocal on the one
player, `V`/`B` solo, `O` swaps in the bed's original vocal (A/B against the
original song), `←→` step partners, `1–5` rate (a normal judgement of the four
ids), `⏎` **Open in Studio** at exactly this placement.

### Discover

Search SoundCloud (tracks, sets, artists), browse an artist and find related
tracks. Every result row says what the upload
prints about itself (tempo, key, VOX/BED) and **◎ fills N gaps** — how many of
those lonely library tracks it could partner (§5.10); nothing outside the
library is analysed, so no measured BPM or key is ever shown. Everything
ticked lands in one **shortlist** column until you **Import** it (the column
sums the gaps it fills) or save it as a **crate** (a reorderable shortlist
that can export URLs / JSON / M3U). **Suggestions** seeds from your library, a
crate or a link (Reciprocal Rank Fusion, §5.10), and its **Library gaps** lists
the vocals with two beds or fewer and the beds with two vocals or fewer, each
group with the search that would fill it; **◎ Shortlist the N that fill
gaps**, then **Import**, is two clicks from suggestions to the pipeline.
The app reads SoundCloud anonymously and never logs in or writes to it.

### Find a match

Say what you want to make and get a handful of mashups to try, without working
down the pair dock: a **genre** (on either song; what the upload says or the
style the analysis heard, matched by whole words, so *House* finds *Deep
House* and *Rap* does not find *Trap*), a **tempo** (± 5 BPM, the vocal's or
the bed's pulse when it plays at half or double time) and an **energy** (Chill
/ Groovy / Peak time: the bed record's third of this library, and Peak time
leaves out beds that land on an intro, outro or breakdown). Each can be
**Any**. After the first **Suggest mashups**, changing one asks again.

Suggestions are pairs already scored, in the dock's own *Easy first* order —
the page filters, it never re-ranks — dealt six at a time (**Show 6 more**, up
to 60), a song at most twice. A pair of songs you have judged on any of their
sections, or hidden, is not suggested, nor is one still waiting for its stems.
With fewer than six matches the list goes on with **close** ones, each missing
exactly one thing, under a heading that says which. The cards, ratings, notes
and player are the dock's. Keys: arrows move · space loop · `1–5` rate · `⏎`
expand · `h` hide · `O` or double-click Studio. The brief is remembered per browser,
and the list survives a trip to Studio.

### Studio

A multi-track DAW over any number of stems: SoundTouch worklet playback (tempo
and pitch decoupled), canvas lanes, SYNC to the project BPM, undo/redo. A pair
arrives aligned — bed stretched to the vocal, transposed by the card's shift,
nudged by the stored offset, high-passed on a bass clash. **Both songs are laid
in full**, with the suggested part highlighted and looping: slide a song under
the highlight to try another moment, drag the highlight's edges on the ruler
(or shift-drag a new one), press **L** to play the songs through and L again to
loop the part. Clicking the ruler outside the highlight plays from there. A
clip can still be trimmed by its edges, and **whole song** brings it back;
**Append next** trims what is laid to its highlight so the next pair can follow.
**The newest pair you
open takes the timeline**; if the one before it was edited it goes to
**Snapshots** first (the 10 latest, counted apart from your own 20), with **Go
back to it** on the message. **Next pair** and **Append next** follow the list
the pair came from: Find a match's suggestions, or the dock. Each lane has tempo,
pitch, offset, gain, a three-band EQ, a duck under the vocal, fades and cuts,
with grey ticks at the suggestion.

**Exports are switched off for now** (the owner, 2026-12-30): Studio's
**Render ▾** (WAV, stems per lane, FL Studio session), the dock's **Export ▾**
(CSV, FL sessions) and the overlay's **⤓ FL export** are hidden by one switch,
`EXPORTS_ON` in `frontend/src/features.js`. The routes, renderers and their
tests stay (§5.11), so setting it to `true` and rebuilding brings them back as
they were. A crate's own URL / JSON lists are not a mashup export and stay.

**Rate this mashup** (the panel's stars) judges what the loop plays, set up as
it is now: the row names the two sections, so a vocal slid onto another
section is rated as that pairing. It is the pair list's own rating, and every
lane's tempo, pitch, timing, section, volume and EQ are saved with it (§5.14).
The star already set takes the rating back, unless the mix has changed since:
then it saves the new settings. A mashup built by hand is rated the same way,
once one song's vocal is looped over another's bed.

**A pair you changed and then rated opens the way you rated it** — your key,
landing bar and section — from the dock, Find a match, **Next pair** or the
overlay (unless you moved its landing there first: then it opens where you put
it). The message says so with **Back to the suggestion**, the panel's head reads
*as you rated it* until you change something, and **↺ all to suggestion** goes
back to the app's own. A pair rated as suggested, or whose Studio star was taken
back or re-rated in the pair list since, opens as suggested.

### ⚙ Settings drawer

Four parts. **↻ Score library** (with a Tight / Balanced / Wide match width and
**restore hidden**). **Bulk reprocess** (re-analyse, re-separate, allin1,
re-download, or **⟳ Refresh metadata** for rows whose import was throttled —
`songs.metadata_partial`), shown only when a track needs it; counts come from
`bulk_worker.staleness`. **Learning**: the ratings (and how many came after you changed the mix in Studio)
and actions collected, the
model's share α of every score and when it next retrains; *Details and roll
back* holds the active model and its held-out AUC against the rules', the last
retrain and why, an AUC trend, the terms that agree with your ears, and
⟳ Retrain now, ↶ Roll back, Rules only. **Storage**: the total, *By kind* (on
disk per kind and per track), the **keep drums, bass and other after allin1**
switch with what it would free, and **⌫ Free … now** for the tracks
already refined). Rating stays one keypress (`1–5`). The scoring weights and
gates have no sliders: they are settings (§4), and what was saved from the old
tuning panel stays in force.

---

## 4. Settings

Resolution order: **environment variable > `settings.json` > default.**
`settings.json` lives in the settings folder (`MASHUP_SETTINGS_DIR`, default
`%APPDATA%\mashup-engine` · `~/Library/Application Support/mashup-engine` ·
`~/.config/mashup-engine`).

| Setting | Env var | settings.json | Default |
|---|---|---|---|
| Audio library root | `MASHUP_AUDIO_ROOT` | `audio_root` | `<repo>/audio` |
| SQLite database | `MASHUP_DB_PATH` | `db_path` | `<repo>/mashup.db` |
| Engine data (datasets, models, sidecars, caches) | `MASHUP_DATA_DIR` | `data_dir` | folder holding the DB |
| Pipeline / download / stem / analysis / quick / enrich / allin1 workers | `MASHUP_PIPELINE_WORKERS`, `MASHUP_DOWNLOAD_WORKERS`, `MASHUP_STEM_WORKERS`, `MASHUP_ANALYSIS_WORKERS`, `MASHUP_QUICK_WORKERS`, `MASHUP_ENRICH_WORKERS`, `MASHUP_ALLIN1_WORKERS` | same names, lower case | `1` / `4` / pipeline / `2` / `2` / `5` / `1` |
| Partners moved up on selecting a track | `MASHUP_PREFETCH_PARTNERS` | `prefetch_partners` | `5` |
| Promising imports: likely Drop-in partners for the top / middle band | `MASHUP_STEM_PROMISE_MANY` / `MASHUP_STEM_PROMISE_SOME` | `stem_promise_many` / `stem_promise_some` | `8` / `3` (one is the low band; priorities 7 / 8 / 9, between a selection's 5 and an import's 10) |
| Demucs threads | `MASHUP_DEMUCS_THREADS` | `demucs_threads` | cores − 1, at most 2 on the Mac's GPU (taken from the one core budget, §2; over the cores is clamped, with a warning) |
| EffNet (TensorFlow) threads | `TF_NUM_INTRAOP_THREADS` / `TF_NUM_INTEROP_THREADS` | — | one analysis worker's cap / `1` (set before the first model loads unless already in the environment) |
| Hook clips pre-cut for the library's best N pairs | `MASHUP_HOOK_WARM_TOP_N` | `hook_warm_top_n` | `2000` (0 pre-cuts every track) |
| Essentia in its own processes | `MASHUP_ANALYSIS_PROCESSES` | `analysis_processes` | on (off: analyses take turns, and the extra processes' memory is saved) |
| Feature cache | `MASHUP_ANALYSIS_CACHE` | `analysis_cache` | on |
| Essentia key profile / rhythm method | `MASHUP_ESSENTIA_KEY_PROFILE` / `MASHUP_ESSENTIA_RHYTHM` | `essentia_key_profile` / `essentia_rhythm_method` | `edma` / `degara` |
| Essentia model downloads | `MASHUP_ESSENTIA_MODEL_FETCH` | — | on (`0` never downloads) |
| allin1 checkpoint | `MASHUP_ALLIN1_MODEL` | `allin1_model` | `harmonix-fold0` (one fold, ~⅛ of the ensemble's inference); `harmonix-all` is the 8-fold ensemble (§9) |
| Torch device (allin1 and Demucs) | `MASHUP_ALLIN1_DEVICE` | `allin1_device` | `mps` — the Mac's GPU — on Apple Silicon, for stem separation only (§5.3); `cpu` elsewhere (`cuda` uses a GPU when torch sees one). Either GPU falls back to cpu when torch does not see it; `cpu` turns it off |
| Demucs window overlap | `MASHUP_DEMUCS_OVERLAP` | `demucs_overlap` | `0.25` (Demucs' default; 0.1 is ~15 % less separation work — listen before moving it) |
| allin1 beside Demucs | `MASHUP_ALLIN1_PARALLEL` / `MASHUP_ALLIN1_THREADS` | `allin1_parallel` / `allin1_threads` | off / `DEMUCS_THREADS` (on: allin1 takes its own gate; split the cores between the two and check memory first) |
| allin1 limits | `MASHUP_ALLIN1_MAX_SECS` / `MASHUP_ALLIN1_MEM_BUDGET_MB` | `allin1_max_secs` / `allin1_mem_budget_mb` | `900` s (longer is skipped) / `6000` |
| Keep drums/bass/other after allin1 | `MASHUP_KEEP_ANALYSIS_STEMS` | `keep_analysis_stems` | on (Settings → Storage shows what off frees; §5.3) |
| Keep the per-frame `.npz` sidecars | `MASHUP_KEEP_ANALYSIS_FRAMES` | `keep_analysis_frames` | on (off puts the fallback cut on librosa transforms) |
| Timing gate / weight / phrase gap | `MASHUP_TIMING_TOL_MS` / `MASHUP_TIMING_WEIGHT` / `MASHUP_PHRASE_GAP_SECS` | `timing_tol_ms` / `timing_weight` / `phrase_gap_secs` | `25` ms / `0.30` / `0.6` s |
| Original-match weight | `MASHUP_ORIGINAL_WEIGHT` | `original_weight` | `0.32` (0 switches the comparison off, with its transpose and landing bar) |
| Slot weight / Drop-in bonus | `MASHUP_SLOT_WEIGHT` / `MASHUP_DROPIN_BONUS` | `slot_weight` / `dropin_bonus` | `0.20` (0 scores as before the term existed) / `0.02` (an order key, never the stored score) |
| Partners every track keeps under the row cap | `MASHUP_RESERVE_PARTNERS` | `reserve_partners` | `8` per side (0 = the cap alone) |
| Learning blend: k / α cap | `MASHUP_LEARN_K` / `MASHUP_LEARN_ALPHA_MAX` | `learn_k` / `learn_alpha_max` | `40` / `0.8` (α = n_strong / (n_strong + k)) |
| Weak-label weights | `MASHUP_WEAK_W_BUILD`, `…_LOOP`, `…_SKIP`, `…_HIDE`, `…_SHOWN`, `…_CORRECTED`; `MASHUP_LOOP_POSITIVE_SECS` | `weak_w_build`, `weak_w_loop`, `weak_w_skip`, `weak_w_hide`, `weak_w_shown`, `weak_w_corrected`; `loop_positive_secs` | `0.30`, `0.15`, `0.10`, `0.30`, `0.03`, `0.30`; `20` s (a verdict is 1.0) |
| Auto-retrain: on / new verdicts / new events | `MASHUP_AUTO_RETRAIN` / `MASHUP_RETRAIN_MIN_STRONG` / `MASHUP_RETRAIN_MIN_WEAK` | `auto_retrain` / `retrain_min_strong` / `retrain_min_weak` | on / `10` / `200` (non-`shown` events) |
| Exploration: one dock slot in | `MASHUP_EXPLORE_EVERY` | `explore_every` | `8` (0 = off) |
| Scoring knobs (`settings.json` or the environment; the app has no sliders) | `MASHUP_EFFORT_WEIGHT`, `MASHUP_SECTION_WEIGHT`, `MASHUP_BPM_MAX_DIFF`, `MASHUP_KEY_MIN_SCORE`, `MASHUP_STEM_QUALITY_MIN`, `MASHUP_MAX_SECTION_PAIRS`, `MASHUP_MAX_CANDIDATE_ROWS`, … | `effort_weight`, `match_weights`, `section_weights`, … | `config.py` (§5.7) |
| Export time-stretch | `MASHUP_STRETCH` | — | `auto` (Rubber Band when ffmpeg has it, else librosa) |

- **There is one pipeline and no switch for it**: htdemucs four-stem
  separation, the Essentia analyser, allin1 sections with the Essentia novelty
  cut as the per-track fallback. `config.current_separation_pipeline()` and
  `current_segmentation_engine()` are constants kept as functions because many
  readers ask.
- **Which database is live is decided by `settings.json`, not by the repo
  path** — check `config.DB_PATH`. **A second library (a benchmark, a test run)
  is a different `MASHUP_DB_PATH` / `MASHUP_AUDIO_ROOT` / `MASHUP_DATA_DIR`**,
  not a flag.
- Path settings and worker counts bind at import (the API answers
  `restart_required: true`); everything else is re-read live.
- `config.save_settings` ignores empty values, so anything that must be
  *unsettable* (the remembered SoundCloud profile, saved profiles) lives in the
  `app_prefs` table instead.
- **Secrets never go in committed files.** Copy `.env.example` to `.env`
  (gitignored and dockerignored). `GET /api/settings` reports a key's presence,
  never its value.

---

## 5. Methodology

Conventions that hold everywhere: **unknown is not bad** (a missing measurement
scores a neutral 0.5 or is stored `NULL`, never 0); **measure, then rank
against this library** (absolute estimator scales are rarely meaningful); **one
implementation per question** (the preview, the plan, the score and the export
read the same functions).

### 5.1 Ingest

- `ingest/sources.py` classifies a link and `normalize_url` canonicalises it
  (https, lowercase host, no `www.`/`m.`, tracking params stripped; a
  SoundCloud track keeps only `?secret_token=`).
- **The library is asked before the network**: `ingest_rows` checks every row
  against the library first (one query) and only enriches the new ones.
- **Dedup is on identity**: normalised URL **or** SoundCloud `track_id`
  (`models.songs_by_identity`), re-checked after enrichment on the batch's own
  connection. A re-upsert through `upsert_song`'s `ON CONFLICT` would reset an
  analysed track to `queued` (§7).
- One import is **one connection and one transaction** (`models.connection`),
  with the pipeline queued after the commit.
- Playlists are enumerated with `yt-dlp --flat-playlist` and hydrated on a
  thread pool (`api/preview_hydrator.py`). Full extraction uses
  `--ignore-no-formats-error` (SoundCloud serves many tracks as DRM HLS).
- **A metadata fetch retries; a dead track does not**: up to three attempts
  with jittered backoff on 429 / 5xx / timeouts, none on a permanent error. A
  row saved without its metadata is flagged `metadata_partial = 1` for
  **Refresh metadata**.
- Every source emits one **canonical row**; `ingest.soundcloud._normalise` and
  `soundcloud_browse.track_row` must emit the same key set.
- **`artist` is the credited artist, not the uploader** (yt-dlp's `artist` /
  v2 `publisher_metadata.artist`, else the uploader handle).

### 5.2 Download

`downloader/download.py`, output `audio/full_song/{title}_{artist}.mp3`.

1. **Anonymous SoundCloud** download (never logged in).
2. If SoundCloud refuses or serves a **≤ 35 s preview**, a **verified YouTube
   substitute**: searches for `artist title` are ranked, and each hit must pass
   `ingest/match_score.assess_substitute` — no rework or altered-audio credit
   the title did not ask for, the same length within `max(6 s, 3 %)`, artist ≥
   0.5 and score ≥ 0.72. Nothing passing is an `error_download` naming the
   closest rejected upload, never a guess.
3. `source_url` becomes the URL the audio really came from and
   `audio_provenance` records the substitution. `origin_url` /
   `origin_duration_secs` are write-once (§7).

Failures are classified in `ingest/errors.py` (`drm / premium / geo / private
/ removed / network / outdated / unknown`) — the one vocabulary for a failed
fetch across download, preview and Discover. **Re-verify** re-checks a file
with ffprobe and replaces a stale preview.

### 5.3 Stem separation

- **One htdemucs pass, four sources** (`stems/separate.py`): vocals, drums,
  bass, other, written as 16-bit FLAC (Demucs' own output depth) under
  `audio/stems/`, each read once, plus
  `instrumental` = drums + bass + other summed in float at the source rate,
  scaled only if the sum would clip and stored at 24-bit. Every `stems` row carries the tag
  `demucs:htdemucs:4:unified`; a row with any other tag is re-separated by
  `do_stems`.
- The vocal stem and the summed instrumental are what playback, analysis, the
  matcher and the exports read. The four sources are what allin1 reads (it is
  trained on htdemucs's sources), handed over so it never separates again, and
  the bass stem supplies the bass chroma. `keep_analysis_stems` off deletes
  drums/bass/other once allin1 has stored its result; Settings → Storage
  shows what that frees and applies it to the tracks already refined
  (`database/storage.prune_analysis_stems`, a job — the vocal stem and the
  instrumental are never touched; a later allin1 run re-separates).
- **Stem quality** (`analysis/quality.py`): *bleed* (correlation between a
  stem and its complement), *HF loss* (top end lost against the mix), *noise
  floor* (RMS where the vocal should be silent), rolled into one 0–1 `quality`.
  Stems below `STEM_QUALITY_MIN = 0.35` are not offered. Measured for the
  vocals and instrumental only (nothing reads the others), once a track's final
  sections exist — the noise floor is read in the sections with no voice, which
  the quick tier's provisional sections cannot say — and cached
  (`librosa.quality`) over the stems, the mix and the quiet windows.
- The subprocess runs with `OMP/MKL_NUM_THREADS = DEMUCS_THREADS`
  (`separate.thread_env`), so the quick tier is never starved by torch.
- **The kept engines on a Mac** (`mac_gpu/`, §1): once set up, one child
  process holds MLX ports of htdemucs and allin1 (`demucs-mlx`,
  `all-in-one-mlx`: the same trained weights) and answers one song at a time,
  so no song pays for loading them. It decodes with FFmpeg as Demucs does,
  applies Demucs' level step and clip rule, and refuses stems that are not
  finite or do not add up to the song. It is let go after five idle minutes.
  Any failure falls back: separation to the torch run below, then the CPU;
  allin1 to its torch engine on the retry. `allin1_device = cpu` turns it off.
  allin1's stored `version` reads `mlx-…` for a track it cut.
  Measured on GitHub's 3-core Apple M1 VM (macOS 15, 2026-12-31) on five real,
  openly licensed songs of 61–215 s, engines already loaded: a separation took
  6–19 s against 21–62 s for torch on the same GPU, and allin1 2–19 s against
  11–42 s for torch on the CPU (one fold; the 8-fold ensemble 13–17 s against
  206–277 s, two songs). The first song adds ~25 s to load. **Agreement**: on
  the same stems, bar lines within 10 ms and every label the same, five songs
  of five. End to end the stems differ, because Demucs shifts each song by a
  random amount on every run, whichever engine runs it. Over four runs of each
  engine per song, two runs of the torch engine named the same sections in 21
  of 30 comparisons and the kept engine against torch in 54 of 80; bar lines
  within 10 ms were 99.6 % either way. A few songs, none of the owner's yet.
- **On Apple Silicon the separation runs on the Mac's GPU** (`mps`, §4). It
  goes through `stems/demucs_mps.py`, which takes `python -m demucs`'s
  arguments: torch 2.5.1 refuses a GPU convolution whose result is over 65,536
  long on any side, and htdemucs's outer time layers are, so the wrapper cuts
  those along time into pieces that give the same samples. It takes 2 CPU
  threads from the core budget, not cores − 1, so analyses run beside it. A
  run that fails, or whose stems are not finite or do not add up to the song,
  is separated again on the CPU (`stages.do_stems`). torch's allin1 (natten has
  CPU and CUDA kernels only) and Essentia stay on the CPU.
  `scripts/bench_demucs_device.py <song>` times the GPU against the CPU and
  compares the stems.
  Measured on GitHub's 3-core Apple Silicon VMs (60 s of synthetic audio,
  2 CPU threads for each device, 2026-12-29): 30.3 s on the GPU against
  101.7 s on the CPU (macOS 15), 31.8 against 86.5 (macOS 26); one 7.8 s
  segment matches the CPU's to 91 dB or better. A real Mac, where the CPU run
  has more cores, and real records are not measured yet.

### 5.4 Track analysis (Essentia)

`analysis/essentia_groups.py` runs on the full mix (rhythm, tonal, loudness,
spectral, effnet), on the vocals and instrumental (loudness, spectral and
chroma; melody on the vocals) and on the bass (chroma only). One decode per
file (FFmpeg for anything compressed — **MP3 never goes through libsndfile**,
which is ~10× slower), and each unit is a cached feature group:

| Group | Measures | Projects onto |
|---|---|---|
| `essentia.rhythm` | **full mix only**: `RhythmExtractor2013` (degara); grid confidence as steadiness × salience; **beat phase** from kick-band `BeatsLoudness`; alternative BPM votes; onset rate; danceability | bpm, bpm_confidence, beat_times, beat_phase · extras |
| `essentia.tonal` | **full mix only**: `KeyExtractor` per profile (edma primary; others vote on confidence); tuning; chords; HPCP | key, mode, camelot, key_confidence · extras |
| `essentia.chroma` | **stems only**: `TonalExtractor`'s per-frame HPCP and its mean — the tonal group without the four key profiles, tuning and chords | the stem's chroma frames (sidecar) |
| `essentia.loudness` | EBU R128 integrated + LRA, true peak, ReplayGain, dynamic complexity, crest, stereo width | loudness_rms · extras |
| `essentia.spectral` | per-frame MFCC, centroid, rolloff, ZCR, flux, flatness, 8/3-band energy; contrast, complexity, dissonance | mfcc, spectral_*, energy, band_energy, waveform_rms · extras |
| `essentia.melody` | **vocal stem only**: `PitchMelodia` → a 50 ms f0 curve | `melody_json` (sung range) + the vocal sidecar's `f0` row |
| `essentia.frames` | the per-frame arrays the tonal and spectral groups already compute — chroma, MFCC, 8-band power, centroid/rolloff/flux/zcr/rms (+ f0 on the vocal) — on one 46.44 ms grid | an `.npz` sidecar per (song, stem) registered in `analysis_frames` |
| `essentia.effnet` | **full mix, analysis stage only**: Discogs-EffNet → 15 heads (genre, styles, voice, gender, danceable, moods, instruments), models fetched on first use | `tags_json` · the mean embedding (→ `embeddings`) |

- **A stem's tempo, beat grid and key are the mix's.** The stems are
  sample-aligned with the mix, separation adds octave errors to stem beat
  tracking, and a key estimate over an isolated acapella is near noise — so the
  vocals and instrumental run no rhythm group and no key panel, and their
  `features` rows take the mix's (`stages._FROM_MIX`; the matcher's
  `_with_full_bpm` does the same). Timbre, loudness and bands stay
  stem-derived, because that is what is heard layered.
- **The quick tier keeps the mix's frame sidecar**, so the full analysis
  serves the mix's tonal and spectral groups from the cache instead of
  decoding the mix and running them again, and the quick tier's provisional
  cut reads the stored frames (on the mix's Essentia beat grid) rather than
  taking a librosa CQT pass.
- **Residual vocal ratio** on the instrumental — how much topline a bed still
  carries — is a cached librosa group (`librosa.residual`).
- **The per-frame sidecars** (`analysis/timeseries.py`) are why the fallback
  cut decodes nothing: ~355 KB a stem for a 4-minute track (~1.5 KB per audio
  second). `essentia.frames` is not a step of its own but a side channel the
  tonal and spectral steps fill when asked, so no other group's version moved
  when it was added (§7).
- **Cost.** On a 220 s song (synthetic, real Essentia, a 4-core VM,
  2026-11-06): quick tier ~8.7 s, analysis ~11.8 s, first cut with quality and
  hooks ~3.1 s — 23.6 s against 43.7 s before the stems stopped running rhythm
  and the key panel and the quick tier kept the mix's frames. Real records and
  the Docker host will differ; `scripts/bench_one_pass.py` measures them.
- `analysis/analyze.py` holds the shared helpers both Essentia and the cut use:
  Camelot table, bar-1 phase pick, grid confidence, BPM fitted through the
  beats (`bpm_from_beats` — never a tempogram bin), Krumhansl key from chroma.
- `GET /api/analysis/status` reports whether Essentia and allin1 can run, the
  models, and per-group coverage.

### 5.5 Sections: allin1, the fallback cut, phrases and hooks

**allin1** (`analysis/allin1_runner.py`, `stages.do_allin1`) runs after the
track's first cut and its pairs, as a job of its own at backfill priority, on
its own pool (`ALLIN1_WORKERS`, 1). It shares the stems gate so it never runs
beside Demucs (unless `allin1_parallel` is on), and a queued refinement waits
while separations are waiting, so an import reaches its pairs first. It runs
one fold of the model by default (`harmonix-fold0`; `harmonix-all` is the
8-fold ensemble, one setting away). One neural pass over the four sources gives beats,
downbeats, beat-in-bar and labelled segments (`intro / verse / chorus / bridge /
inst / solo / break / outro`). The kept sources are written as 16-bit WAV into
the exact folder allin1's `demix()` checks, so it never separates again
(`hand_over_demix`; a second Demucs run is logged once as a warning).

- **Stored** (`allin1_analysis`, a few KB a track): beats, downbeats, beat
  positions, BPM, segments, the downbeat activation at each downbeat, at beat
  resolution `beat_conf` and `downbeat_conf_beats`, and each segment's
  probability for all ten Harmonix labels. The 100-fps arrays are dropped as
  soon as the summary exists. Per-bar, per-stem embeddings go to
  `allin1_embeddings`. Cached as `allin1.analysis` (version 2) with the live
  model setting in its `params()`.
- **Sections** are measured by **the same per-section code** as the fallback
  cut (`detect_sections(fixed_segments=…)`, allin1's downbeats as bar lines) and
  stored in `sections_allin1` with indexes from `ALLIN1_SECTION_BASE` (1000;
  §7). Labels map to the app's: break → breakdown, inst/solo → drop when loud.
- **Failure is non-fatal**: one retry, then `allin1_state = 'failed'` with the
  reason; a track longer than `allin1_max_secs` is `skipped`; a run whose
  estimated memory exceeds `allin1_mem_budget_mb` is refused.
- **Skipped when it cannot change pairs** (`stages.allin1_cannot_help`): its
  sections only matter through a usable vocal section or a usable bed
  section, so a track whose vocal stem **and** instrumental are both measured
  under `stem_quality_min` (after the first cut, §5.3) is `skipped` with the
  reason, and keeps the first cut's sections. An unmeasured stem is never
  bad, one usable stem is enough, and a minimum of 0 skips nothing. Skips are
  counted by reason (`alignment.allin1_state_counts`: `Skipped: no usable
  stem` / `Skipped: too long`) on the Queue's compute line.
- Measured on real audio (27 tracks, `harmonix-all`, CPU): the stage 330–1080 s
  a track (mean 662 s, ~525 s of it inference — median 468 s), peak resident
  3,280 MB. A single fold is ~⅛ of that inference; its accuracy against the
  ensemble is what `scripts/bench_allin1_models.py` measures (§9).
- After its sections land: stem quality and the preview hooks on them, then a
  re-score of the track.

**The Essentia cut** (`analysis/structure.detect_sections`) runs on the quick
tier's provisional pass, and straight after the analysis as the track's first
cut — **unless allin1 has already cut it** (`pipeline_worker._wants_essentia_cut`),
which also makes it the fallback when allin1 fails:

1. Beat-synchronous chroma + MFCC → self-similarity → checkerboard novelty →
   peaks are boundaries. Read from the stored frame sidecars and the Essentia
   beat grid when both exist (no decode, ~0.16 s a track), else from librosa
   transforms (keyed apart in the cache — different answers, §7).
2. **Phrase snapping** onto the 8-bar grid counted from the beat phase, only
   within tolerance and above the minimum section length.
3. **Labels** by explainable heuristics: the repeated, loud, vocal-heavy
   cluster is the chorus; a voiceless section (vocal presence < 0.4) is a
   **drop** when loud, else a **breakdown** — never a verse.
   `models.relabel_sections` re-runs the labeller over stored values, so a
   labeller change reaches a library without re-analysis.

**Bar lines keep the beats' exact times.** A frame index says which 46 ms
frames a beat owns; a section's edges, beats and bar lines are the beats
themselves (structure v6). Cuts stored before that were rounded to the frame and
about half of allin1's lost their first bar line; Score library puts them back
once from the stored beats (`alignment.repair_bar_lines`), with no audio read
and every judgement kept on its section.

**Per-section measurements** (both cuts): own BPM (`bpm_source`), grid
confidence, energy and its trend, bar count, phrase length, `section_class`
(`vocal / instrumental / mixed / unknown`), per-stem chroma (`chroma_vocal`,
`chroma_bed`, `bass_chroma` from the bass stem), `vocal_activity` (share of
frames sung), per-stem 8-band occupancy, and `f0` (sung median and range, from
the melody curve, else from the vocal sidecar's copy).

**Provisional sections.** The quick tier cuts from the mix before any stem
exists (`provisional = 1`, `section_class = unknown`). They are stale the
moment a vocal stem exists (`bulk_worker._sections_stale_sql`), so the full
pass replaces them. The quick tier never uses stems on disk — before a
re-separation those are the previous audio's.

**Re-cut sections keep your judgements** (`models.remap_feedback_sections`,
inside `replace_sections`' transaction): each judged section is carried to the
new section holding more than half its time, else flagged `sections_stale`.

**Vocal phrases** (`analysis/phrases.py`, `vocal_phrases`): on the vocal stem's
frame RMS, a phrase starts where singing follows at least `phrase_gap_secs` of
quiet; each start snaps to its nearest downbeat and keeps the signed **pickup**
(negative = anacrusis). Computed on allin1's bar lines.

**Hooks** (`analysis/hooks.py`): per role, the 16 bars worth previewing — the
most confident sung chorus for a vocal, the drop for a bed — snapped to a
downbeat; `hook_worker` pre-cuts clips (one render per clip at a time, atomic
rename) so a keypress sounds in well under a second — **only for a track that
is a side of one of the library's best `hook_warm_top_n` (2,000) pairs**
(`hook_worker.warm_or_defer_hooks`). Any other track's stale clips are
deleted and its clips are cut on the first request (a seek-and-copy, ~33 ms);
a deferred cut is timed as `hooks.deferred`. Every pair audition already
cuts from the row's play spans on request (§5.7).

### 5.6 Near-duplicate uploads

`matcher/dedup.py` clusters Original / Extended / Radio Edit / remix /
re-upload variants so they do not pair with each other: the title is
normalised to the work; same title **and** artist = variant; same title,
different artist = variant only if the **EffNet embeddings** agree (cosine ≥
`AUDIO_CONFIRM_MIN`, 0.95; `attach_embeddings` reads them from `embeddings`).
It replaced a mean-MFCC cosine that 93 % of random pairs cleared. A track
without an embedding yet confirms nothing, and is re-clustered after its
analysis writes one. The threshold has not met real records:
`scripts/dedup_report.py` (read-only) prints how it splits a library —
same-title pairs against random ones, and the pairs nearest the line. A cluster lives
inside one normalised-title group, so `assign_variant_cluster` re-clusters
just that group after each analysis and gives exactly the answer a full
`rebuild_variant_clusters` would (pinned by a test; the rebuild is the manual
repair after a deletion).

### 5.7 Pair scoring

`matcher/match.py::score_all_pairs`, a background job that rewrites
`mashup_candidates` (one run at a time, `_SCORE_LOCK`). `score_song_pairs` is
the per-track version the pipeline calls; it replaces only that track's rows,
skips the instrumental-over-instrumental pass and never writes `last_score`.
A track with a mix row and no stems stands its mix in for both
(`scorer = provisional`).

**Gate.** BPM within `BPM_MAX_DIFF = 16` after reading the other side at half,
normal or double time; key gate off by default (`pitch_cost` prices a
transpose); excluded tracks, same-song and same-variant pairs never score.

**Song-level sub-scores** (weights normalised live, `config.MATCH_WEIGHTS`):
`bpm_score` (0.22), `key_score` (0.26, replaced by measured harmony once the
section pair is known), `energy_score` (0.17, loudness z-scores within each
stem kind), `timbre_score` (0.20, MFCC c1–12 z-scored, cosine; moved onto
collision for vocal-over-bed), `collision_score` (0.15, `1 − Σ min` over the
8-band occupancy). The Camelot transpose (`compute_semitone_shift`) is the
smallest that lands the bed within one wheel step of the vocal — never more
than ±2 st.

**Effort** (`matcher/effort.py`, each 0 = free … 1 = maximal): stretch (0.30),
pitch (0.30), tempo fold (0.15), grid confidence ranked in the library (0.15),
key certainty ranked in the library (0.10), and — on top of those five, so a
pair without it costs what it always did (the total is clipped at 1) —
**allin1's downbeat confidence** ranked in the library (0.05,
`effort_downbeat`): its mean
downbeat activation (`allin1_analysis.conf_mean`, carried by `_full_by_song`
as `downbeat_confidence`, never into `bpm_confidence`) — a bar 1 the model
was unsure of is one you check by ear. A track allin1 did not cut is certain
(cost 0), as a missing grid or key confidence is. It is not a learned
feature of its own (`FEATURE_NAMES` would refuse every trained model); the
model sees it through `score_rule` and `score_effort`. `score_total` = weighted fit −
`EFFORT_WEIGHT` (0.25) × effort. Labels Free / Light / Heavy; **Heavy whatever
the total** at ≥ 4 st or ≥ 8 % stretch.

**Section pairs** (`matcher/sections.py`). For each surviving song pair,
`top_section_pairs` scores usable vocal sections × bed sections and keeps at
most one row per vocal section. Section-fit terms, normalised: `duration`
(0.35 — phrase fit in bars: a shorter bed looped, or a clean part of a longer
one), `voice` (0.25), `phrase` and `rhythm` (0 by default). **What a section is
called never counts**: a chorus over a drop is worth what a verse over a
breakdown is. `label` and `structure` read the names, so they are stored for
the term report and weigh 0 whatever `section_weights` says. Usable sections
are taken loudest first (a tie-break only); intros and outros are never used,
and the preview hooks (§5.5) still look for a chorus or a drop, because a
preview ranks nothing. Room, coverage and energy match are
stored at weight 0 for the **term report** (`matcher/term_report.py`,
`GET /api/mashups/term-report`; Settings → Learning names the terms that agree
with you: AUC and Spearman of each term against your 4–5 vs 1–2
ratings, once there are 10 of each). The section fit is blended in at
`SECTION_WEIGHT = 0.25`.

**Measured harmony** (`matcher/harmony.py`): cross-correlate the vocal
section's `chroma_vocal` with the bed's `chroma_bed` over 12 rotations, net of
what each transpose costs; the best rotation is the transposition and replaces
`key_score`. "Unsure" is the library's 20th percentile of confidences
(`app_prefs.harmony_unsure_below`). **Bass clash** advises a high-pass.

Where the original match (below) compared the pair, its transpose is used
instead, the vocal's notes are judged at it, and `key_score` is half each
(`harmony.pair_harmony`).

**The original match** (`score_original`; `matcher/original.py`). A vocal
already has one bed it certainly works with: its own instrumental. So a new
bed is compared with that one, bar for bar, where the placement puts them:

- **chords and bass** (0.6) — each bar's mean chroma of the two instrumentals
  (0.75) and the two bass stems (0.25), averaged over the overlap at the best
  transpose, net of what moving the bed costs;
- **tonal balance** (0.2) — how alike the two sections spread over eight bands;
- **level** (0.2) — whether the two rise and fall together, each bar's level
  against its own song's loud bars.

It answers two more questions. The **transpose** is the one at which the two
instrumentals agree, a far sharper reading than a melody's notes. And the
vocal's **landing bar** is where they agree best: the bed section's first bar,
or 8 or 16 bars in (`phrase_align.LANDING_BARS`), tried best first and still
subject to the timing gate. The first bar keeps its place unless another beats
it by `LANDING_MARGIN`.

It takes `original_weight` (0.32) of the pairing's fit, the timed fit and the
slot sharing the rest as they would without it, in one blend (`sections.placed_fit` → `section_score.slot_fit`), and sets the
order a vocal section's beds are tried in. A pair that cannot be compared
stores `NULL` and takes `ORIGINAL_TYPICAL` (0.50). The bars (`song_bars`, about
5 KB a song) are averaged from the frame sidecars the first time a song is
scored, and again when its stems or its bar lines change: nothing is decoded or
re-analysed. Weight 0 switches the whole comparison off.

**The bed's transpose has one definition**, `matcher/recipe.bed_shift`: the
measured shift when it is sure, else the Camelot estimate (§7). **The recipe**
(`recipe.pair_recipe`) is everything done to build a pair — fold, stretch,
transpose, nudge, loop, the bed's level (brought to the integrated loudness of
the vocal's own instrumental), the high-pass — and what to watch for.

**One grid per pair.** The conform ratio and the bar lines it is judged against
come from the same analyser. The stored track BPM is a line fitted through the
beats (`analyze.fitted_bpm`), never the raw estimator output, so `features.bpm`
and `feature_arrays.beat_times` describe one tempo; and once allin1 has tracked
a track's downbeats the tempo of **its beats** becomes the scoring tempo
(`match._full_by_song`), because the pairing is placed and timed on those
downbeats. It is a line through them (`alignment.allin1_bpm_by_song`), not the
`bpm` allin1 reports: that is a whole number voted from 10 ms beat gaps, often
one off, and a bed stretched by it drifts past the timing gate within eight
bars. The refinement is taken only inside the estimate's own octave
(±6 %), so a half/double-time disagreement — or a BPM corrected by hand — is
kept rather than re-folded, and `bpm_confidence` stays Essentia's (allin1's
`conf_mean` is a downbeat activation, not comparable with the grid confidence
`effort_grid` ranks across the library).

**Phrase placement and the timing gate** (`matcher/phrase_align.py`). A pair
hangs off the vocal section's first sung phrase and a bed downbeat; every
vocal bar line in the overlap is matched to the nearest conformed bed bar line.
A bed section's downbeats stop one bar short of its end (the next section owns
that line), so the bed's grid is **closed by its own end** when that end is a
bar line — within ⅛ bar of the next expected downbeat (`closing_grid`; a
section cut mid-bar keeps its downbeats alone). Without it an overlap cut by
the bed's end matched the vocal's last bar line to the bed's line a bar
earlier and failed the pair for a bar it never plays wrong; `place`,
`place_cached` and the overlay's band all read the closed grid. A worst error over `timing_tol_ms` (25) or a phrase ratio outside
`TIMING_PHRASE_RATIOS` drops the pairing (the next-best bed section is tried).
The ratio is the vocal phrase's bars over the bed section's: a phrase that
fills the bed or a clean part of it (down to 4 bars over 32) scores 1, a bed
looped 2× 0.9 and 4× 0.75;
passing pairings blend `score_timing` in at `timing_weight` (0.30). Rows store
the timing terms, `engine` (`allin1`, or `essentia_fallback` for a side allin1
did not cut), `engine_version` and `pipeline`.

**The slot** (`score_slot`; `matcher/section_score.py`,
`phrase_align.slot_phrase_fit`). Where the bed's **own vocal** used to sing,
how well does the incoming one replace it? For a placed pairing, from stored
values only:

- **phrase match** (0.65) — once the pair is placed, how close each incoming
  phrase start (and its pickup) lands to the nearest start of the bed's
  original vocal: within a beat scores by how near, a bar away scores 0. A bed
  whose song has phrases but none in this section stores a 0 that is not
  scored (there is no start to miss); a song with no phrase rows is unmeasured;
- **register** (0.35) — the incoming vocal's sung median (`f0`) against the
  original's after the bed's transpose: 1 within 2 st, 0 an octave apart.

The slot is the blend of the parts that were measured. A bed section nobody
sang over (`slot_occupancy`, its own `vocal_activity`, under 0.25) has nothing
to compare: its slot is stored `NULL` and the fit takes `SLOT_TYPICAL` (0.80,
what a sung bed's slot averages), so a bed is neither preferred nor marked
down for having carried a vocal. The blend replaces `slot_weight` (0.20) of the
pairing's fit, after the timing blend, so it decides *which* bed section a
vocal section is paired with — and which of a section's bed candidates are
placed at all — and reaches `score_total` through the section fit. Because it
needs the placement it lives beside the timing score
(`sections.placed_fit`), not in `score_section_pair`. The transpose it reads
is the original match's, else the Camelot estimate for the two songs.

**Phrase windows** (`phrase_align.best_window`). For each **kept** pairing,
the 8- or 16-bar window to build and to play: a vocal phrase start (the
pairing's own phrase first, then the vocal's other phrase starts) over **the
bed bar the placement puts under it** — a window is a stretch of its
placement, never a placement of its own — where every bar line of the window
holds within the timing tolerance where the placement puts it. Scored on
that tightness (0.4), the share of the vocal's bars that are sung (0.3) and
the share of the bed's bars its own vocal sang (0.3). Stored as `window_bars`,
`vocal_window_bar`, `bed_window_bar` (bar indexes from each section's first
downbeat), `score_window`, and where it plays in the vocal's seconds:
`window_vocal_start` (its first downbeat), `window_vocal_onset` (that
phrase's pickup) and `window_vocal_end`. It never moves a rank; the overlay
shows it ("build 16 bars: vocal bar 1 over bed bar 1") for whichever landing
is chosen, and every consumer plays it (below).

**Playing the placement** (`phrase_align.play_spans`). Where a placed pairing
starts sounding, one definition for every consumer: the vocal at its phrase
**pickup** (`vocal_phrase_start`, never after the phrase's downbeat) and the
bed at the point under it once conformed — the landing less the pickup at the
bed's rate — so the two clips start together and the phrase's downbeat meets
the landing `play_lead` seconds in. **With its phrase window the pair plays
the window**: from the window's first phrase at its pickup to the window's
end, the bed under it by the same alignment (`vocal_play_end`,
`bed_play_end`; None = the sections' ends, for a row without a window). Every
listing row carries `vocal_play_start`, `bed_play_start`, `play_lead` and the
two ends; both docks' loops cut their clips from them,
Studio lays both songs whole at the placement and highlights and loops the
overlap of the spans (no trim, so the rest of each song is a drag away), and
the FL session starts and ends both files there, with bar 1 on the window's first downbeat. Clicking a bar in the
overlay plays from that bar to the sections' ends.

**The ghost-slot overlay** (`matcher/overlay.py`; Track detail, §3). For one
section pair it prices **every landing** — each bed downbeat of the bed
section with room for four bars after it — of the vocal's chosen phrase
(`phrase_align.vocal_phrase_options`; the first is the library run's):
`sections.place_pair` with that landing (and phrase) forced, then exactly the
section search's blend (`score_section_pair` → `timed_fit` → `placed_fit`), the measured harmony and section fit on `match.pair_context`'s
song terms (the context `score_pair` itself is built from), `sections._pair_row`
→ `candidate_dict`, and the active model's blend as Segments applies it. So the
library's landing is `score_pair`'s stored row column for column, and every
other landing is the row the scorer would store had it landed there (`gated`
when it would fail the timing gate). Each landing also carries its fit band —
per vocal bar on the bed's timeline: the bar line's error against the nearest
conformed bed bar line (`place`'s own per-bar error), the two bars' mean chroma
from the frame sidecars at the pair's transpose, a bass clash, and whether the
incoming vocal and the bed's own vocal sang there — the incoming phrase starts
on the bed's timeline (`overlay.on_bed`), its best window and its play spans.
Stored values only; nothing is decoded.

**Drop-in** (`matcher/compat.py`: `dropin`, `dropin_sql`). A pair is a Drop-in
when all hold:

1. **the keys mix** — `camelot_compatible`: the same key, one step round the
   wheel, or the relative major/minor — as the songs stand or with **the bed**
   moved by at most one semitone (the pair's `bed_shift`). The vocal is never
   shifted, and measured harmony never widens the rule;
2. **tempo within 3 %** after the half/double fold;
3. **the pairing is at or above the library's 70th percentile of its own
   kind** — over a sung bed section on `score_slot`, over one nobody sang on on
   `score_section` — of a random sample of the library's gated pairs, taken by
   Score library (`app_prefs.dropin_floor`: `slot`, `fit`). The stored table
   cannot say: it keeps the best rows;
4. **it passed the timing gate.**

The two songs' part of that (the tempo window, and whether the keys mix as
they stand or a semitone either way) is stored on the row as `dropin_mask`
with `camelot_shift`, so the same rule runs in SQL: `dropin=1` filters the
library, `order=dropin` lists Drop-ins first, and `order=easy` — the route's
default — is tier, then Drop-ins, then score. `dropin_bonus` (0.02) is added
to a Drop-in's score **in the order only**; the stored total never moves, and
a pair that failed the timing gate is not stored at all, so it cannot be
lifted. Every row carries `dropin`, `dropin_reason` (why, or the first rule it
missed) and `slot_reason`.

**Alignment** (`matcher/alignment.py`): `alignment_offset` is how far to move
the conformed bed so its downbeat lands under the vocal's — `None` without a
grid. **Plan** (`matcher/plan.py`): target BPM, stretch, shift, ranked section
options and per-lane suggestions Studio's ticks read.

**Listing** (`get_candidates_enriched`): SQL filters, hidden pairs and excluded
tracks removed, a greedy per-song cap (never counting the scoped track), a cap
on pairings of the same two songs, the easy-first / Drop-in / surprise /
uncertain-first orders, `pairing_count` / `pairing_rank` for the stepper. A row's
`score_percentile` and `energy_pct` are SQL's `PERCENT_RANK` within its combo
type, read from two sorted columns kept per state of the table
(`models.candidate_ranks`) rather than from a window over the whole table on
every request; a percentile filter or tier becomes a comparison on
`score_total`. The orders that sort on an expression — easy (the default),
Drop-in, tier, and score with the Drop-in bonus — would make SQLite build
every row of the table, correlated subqueries and all, to return forty. Each
is bounded by `score_total` from below, so library-wide they run first over
the top slice of each combo type's scores (an index range) and keep the answer
only when its last row provably outranks anything under the slice; otherwise
the slice widens, and the last resort is the whole table
(`models._bounded_listing`, pinned against the whole-table query).

**Scale** (`match._score_pruned`, `_TopRows`, `phrase_align.place_cached`). A
run keeps the best `max_candidate_rows` rows per combo type, so a run that
could store more does not price every song pair:

1. every gated song pair gets a **ceiling** — the most any of its rows could
   total: its own song terms, the key term at the best harmony its sections'
   chroma could measure, a free transpose, its sections' best voice, a perfect
   duration fit, a perfect grid, a perfect slot and a perfect original match;
2. pairs are priced exactly, in tiers of falling ceiling; once the keeper is
   full a pair whose ceiling is under its cut is skipped, and the run ends when
   the cut reaches the next tier's ceiling;
3. ties at the cut are settled from each row's place in emission order, the
   rule the old in-order heap applied, so the order pairs are priced in does
   not show.

**Every track keeps its best partners** (`match._Reserve`,
`reserve_partners` = 8). The cap keeps the library's best rows overall, and at
a few thousand tracks most tracks' own best beds are not among them — a full
run at 10,000 synthetic tracks left 5,422 tracks with any stored partner as a
vocal and 3,651 with five. So on top of the cap, each track keeps the best row
of its best partners on each side (as the vocal, and as the bed). In a pruned
run that is a bounded **search**, not a certificate: once the cap is settled,
every track has its 24 most promising unpriced partners (by ceiling, per side;
`match.RESERVE_SEARCH` × the reserve) priced, and a track still short of 8 —
many pairs fail the timing gate and give no row — has its next most promising
priced round by round, up to 128 in all (`RESERVE_SEARCH_MAX`). Every reserved
row is the true row for its pair; whether it is the track's true best is what
the search may miss (a test measures it against pricing every pair). An exact
certificate was tried first: at 10,000 tracks its rounds had not ended after
four hours, because a ceiling is loose by the duration, grid and slot it
assumes.

The gate and every row's arithmetic are untouched: with the reserve off, the
stored table is the one pricing every pair stores (pinned by a test that runs
both on one library).
What changes is what is never built — and the timing counts in the log and in
`last_score`, which now cover the pairs that were priced. A per-track run and
a library too small to overflow the cap price every pair. A learned model
does not stop the pruning: the rule selects the rows, and the model's blend
is applied to the rows it kept (§5.8). Within one pair, each section's
own work (its bar lines, its phrase, its voice term, its unit
chroma) is done once per run, not once per partner, and a row is put in its
stored shape only when it is kept.

### 5.8 The learning loop

`matcher/learning.py`. The ranking learns from what you say about a pair and
what you do with it, retrains on its own, and never ranks worse than the rules.

- **Labels.** *Strong*: every `pair_feedback` verdict — love = 1, ok = 0.6,
  no = 0 (it reads `verdict`, never `rating`, §7). *Weak*, from `pair_events`
  and their folded summary: building with a pair (`open_studio`, `render`,
  `fl_export`, `export`) is good (`weak_w_build` 0.30), a `loop_play` of
  `loop_positive_secs` (20 s) or more mildly good (0.15), a `skip` mildly bad
  (0.10), a `hide` bad (0.30), and `shown` in the top five with nothing else
  done a very weak bad (0.03). Per pairing they add up to a soft label
  (good ÷ (good + bad)) with that weight; a verdict on the pairing (or a
  section-less verdict on its song pair) overrides them. Documented mix pairs
  stored by the removed Mixes page stay positives, with sampled undocumented
  negatives at the skip weight.
- **Studio corrections** (`matcher/corrections.py`, from `studio_ratings`,
  §5.14). A star given in Studio judges the mashup as it was set up there. When
  that is another transpose, another landing bar (the bed moved two beats or
  more) or another section than the app had suggested, the verdict's features
  are those of **what was heard**: the overlay's `score_placement` with that
  landing and transpose forced. If it was loved, the **suggestion is a weaker
  example** beside it, a bad one at `weak_w_corrected` (0.30), unless you judged
  that pairing yourself, or what was heard could not be priced (the verdict then
  falls back to the stored row, which with the sections kept is the suggestion
  itself). The newest star on the pairing stands: one given later
  in the pair list describes the pair as suggested again. Tempo, levels, EQ,
  fades and nudges under two beats are kept but not learned from.
- **Features.** `matcher/features.pair_features` — one function for train and
  serve — now also reads the pairing's **scored row**: the rule's total
  (`score_rule`), measured harmony, the section terms, effort, timing, the slot
  and its parts, the phrase window, the Drop-in verdict (`compat.dropin`, with
  `recipe.bed_shift`) and the original match with its parts
  (`ROW_FEATURE_NAMES`, at the end). What a section is called is not a feature. A verdict whose pairing a re-score dropped trains with
  `row_known = 0` and neutral row terms; a weak label without its row is left
  out. The song-level half is memoised per song pair (`song_cache`).
- **The model.** sklearn's `HistGradientBoostingClassifier` with sample weights
  (a soft label y is y of a positive and 1 − y of a negative), on columns cut
  at their own quantiles first (≤ 255 values each, `learning.QuantizedHGB`:
  its weighted binning otherwise costs ~9 s a fit), out-of-fold
  AUC with `GroupKFold` by vocal song, calibrated on grouped folds (isotonic
  from 1,000 rows, Platt below), beside a logistic baseline. Nothing trains
  before 10 verdicts with 3 each side.
- **The shrinkage blend.** `score_total = (1 − α)·score_rule + α·model_prob`,
  α = n_strong / (n_strong + `learn_k`), capped at `learn_alpha_max`, n_strong
  the verdicts the active model learned from. No model, or α = 0: every total
  is the rule's to the bit (`score_rule` = `score_total`, `model_prob` NULL).
  The **rule picks the rows** — the gate, the pruned run, the cap and each
  track's reserve are the rule's — and the blend re-orders them: Score library
  and a per-track score apply it to the rows they just wrote, and activating,
  rolling back or retraining re-blends the stored table in place
  (`blend_table`, the one writer of a blended total; a job). Segments blends
  its live rows with the same `Blender` over the rule's best 4 × limit
  (`segment_match.POOL_FACTOR`), so a live row and its stored twin agree to
  the digit. A model with no verdicts behind it (one the removed
  Train-from-mixes panel made) has α = 0 and changes nothing.
- **Shadow evaluation.** A trained model is activated only when it is at
  least as good as the active model — or, with none active, the rule — and
  its held-out AUC on all your verdicts is at least the rule's on the same
  verdicts. Against an active model the two are compared **like for like on
  the verdicts given since the active one was trained** (`_fresh_comparison`):
  the active model's AUC on verdicts it never saw against the candidate's
  out-of-fold AUC on the same ones. Its own AUC as recorded when it was
  trained — on fewer, older verdicts, and lucky at times — is the bar only
  until there are 3 fresh verdicts each side (`MIN_PER_CLASS`), so a lucky
  model cannot lock every later one out. The comparison used is stored in the
  model's metrics (`gate`), with the verdict watermark it was trained to
  (`strong_max_id`). Every model records its feature names (a
  mismatch is refused: such a model ranks nothing, sets no bar, and is
  retrained once at the next idle moment), counts, metrics, α and the decision in words;
  **rollback** re-activates the model active before it (or the rules).
- **Auto-retrain** (`learning.tick`, once a minute from the server): when
  `retrain_min_strong` (10) new verdicts or `retrain_min_weak` (200) new
  non-`shown` events have arrived since the last train, and only while no
  stage queue holds a track and no pipeline, scoring or bulk job runs — never
  beside a separation. `app_prefs.learning_state` keeps the last train's
  watermarks and result.
- **Exploration** (`api/routes/mashups._with_exploration`): with a model
  active, one dock slot in `explore_every` (8) is an unjudged pair the rule
  rates at least as highly as the page's lowest row and the model is least
  sure about (`model_prob` nearest 0.5, the `uncertain` order), labelled
  (`explore`, `explore_reason`; its events carry scorer `explore`). Inserted
  beside the ranked rows, never instead of one; the next page's offset counts
  only ranked rows.
- **Cost** (4-core VM, synthetic): see §8.

### 5.9 Search ranking and stored mixes

- **Search hits** are scored with
  `(0.65·title + 0.35·artist) × duration × padding × version × plays`
  (`ingest/match_score.py`), for the download fallback's search and the
  "Wrong audio?" picker alike.
- **Mixes imported before the page was removed** keep their rows (`mixes`,
  `mix_tracks`, `mashup_pairs`), read only as training positives
  (`matcher/features._documented_pairs`) and only through the trust gate
  (`models.is_trusted_link`): manual, scraped, ingested and library-matched
  links, or an auto link at score ≥ 0.72, duration ≥ 60 s and artist ≥ 0.5.

### 5.10 Discover recommendations

`ingest/soundcloud_recommend.py`: up to 25 seeds, 20 related tracks each,
fused by **Reciprocal Rank Fusion** (`Σ 1/(10 + rank)`); owned tracks removed;
artists scored over the whole pool. The browse layer spaces requests
(0.35 s + jitter), honours 429 `Retry-After`, caches, and opens a breaker after
repeated failures.

**The value preview** (`ingest/fit_hints.gap_fills`, on every Discover row
and every suggestion): which **library gaps** (`GET /api/discovery/gaps`:
vocals with ≤ 2 beds and beds with ≤ 2 vocals, by 5-BPM band, kept a minute)
an upload could fill, from what it says about itself only. Its printed role
rules a need out (an acapella is no bed, an instrumental no vocal; an
unmarked song can be either once separated); its printed tempo must fall in
the band (half/double time, 6 %) — or, with none printed, its genre must
share a word with the band's commonest genre; a printed key narrows the band
to the tracks within one Camelot step. N is the lonely tracks it could
partner. Never a tempo or key nobody printed: a key that is also a word ("Here
I Am", "Bring Em Out", "5 A Day", "2 A.M.") is read only where it stands apart
as a label (`fit_hints._printed_key`).

### 5.11 Rendering and export

Nothing in the app calls this while `EXPORTS_ON` is off (§3 Studio); the code
and its tests are kept.

- `render/dsp.py`: stretch and shift with **Rubber Band** (ffmpeg's filter)
  when available, else librosa's phase vocoder; fades, Butterworth filters and
  a three-band EQ by the Web Audio formulas.
- `render/master.py`: ITU-R BS.1770-4 loudness, true peak by the standard's 4×
  interpolator, a lookahead limiter 0.1 dB under −1 dBTP; with a target the mix
  is brought to it in two passes, without one a quiet mix is never boosted.
- `render/mixdown.py`: N clips rendered three at a time, summed, mastered. A
  clip's `offset_sec` is where its **first rendered sample** lands (§7). The
  duck keys on every vocals clip exactly as Studio's graph does (test-pinned).
- **FL session** (`render/session.py`): one folder per pair, each stem trimmed
  and conformed so **bar 1 is at 0:00** (hung off the phrase placement — the
  window's first downbeat when the pair has one, and the files end with it), a click
  track, ID3 BPM/key tags, a README with the recipe and a grid check, and a
  `session.json` that round-trips into Studio. Studio's lane state (rate,
  transpose, nudge, trim) is baked in; level, fades, filters, EQ and duck are
  left to the mixer. A Studio trim at the pair's play span (§5.7) is the
  placement, not a trim — so the pickup before bar 1 survives an export from
  Studio — while a trim moved by hand still wins. A placement chosen in the
  overlay arrives as `placement: {phrase, offset_bars}` and is re-priced
  server-side (`overlay.placement_for`), used even when it fails the timing
  gate, because it was chosen by ear.
- **Pair list** (`render/exports.py`): a CSV of the dock's top N or ★ Keepers,
  with each pair's start time as if the list were played back to back, 32 bars
  apiece at its landing tempo.

### 5.12 API contracts

Each shape below is pinned by a contract test.

- **View preferences** (`api/routes/prefs.py`): `GET/PUT
  /api/prefs/library-view` (columns keyed by id), `GET /api/prefs/mode-views`
  and `PUT …/mode-views/parts` (the Parts tables' filters and sorts — one entry
  per mode, so no surface overwrites another's; `hooks/useModeView.js` restores before it ever saves), filter
  presets, and
  `GET /api/prefs/sets-backup` + `POST …/seen` (where migration 11 wrote the
  removed Sets, until the UI has said so once).
- **The Library payload** (`GET /api/tracks`, `api/routes/tracks.py`): every
  track with its features, stems, sections summary, pair summary and
  attributes. The encoded body and its gzip are kept until SQLite's
  `PRAGMA data_version` — read on one long-lived connection of the route's own
  — says any connection committed, and built once at server start
  (`warm_library_cache`). Served gzipped when the browser asks.
- **The ranking weights**: every dock listing (`GET /api/mashups`) carries `tune` —
  the generic normalised `match` weights, `section`, `slot`, `original`, `effort`,
  `dropinBonus` and the active model's `alpha` — the weights its totals were
  ranked with. The Why bar (`frontend/src/why.js`) reads them: its parts add up
  to the row's stored total (`tests/test_why_bar.py` runs it under Node against
  the route).
- **Find a match** (`GET /api/mashups/suggest?genre=&bpm=&energy=&limit=`,
  `api/routes/mashups.suggest`): listing rows plus `near` — null for an exact
  match, else the one thing it misses (`tempo` within 12 BPM, `energy`,
  `genre`) — and `exact`, their count. The filters are `models.brief_sql`,
  handed to `get_candidates_enriched` as `extra`. `GET
  /api/mashups/suggest/options` is what this library can be asked for; a genre
  it offers always finds something.
- **Pair confidence** (`matcher/compat.py`): every pair row carries
  `confidence_tier` (`strong` ≥ 75th percentile, `good` ≥ 65, `maybe` ≥ 50,
  else `long_shot`, one tier down when the harmony is unsure) and `compat`
  (key, BPM, genre). `tier=` and `order=tier` are the same rule in SQL.
  Every row also carries `dropin`, `dropin_reason` and `slot_reason` (§5.7);
  `dropin=1` and `order=easy|dropin` are that rule in SQL.
- **Queue readability** (`api/queue_eta.py`): every job carries `eta_secs` and
  a one-sentence `summary`; estimates are this library's median per
  audio-second; no history is `null`, never 0.
- **Embeddings**: the EffNet mean embedding is copied from `feature_cache` into
  `embeddings` after each analysis (`models.sync_embeddings`, also
  `POST /api/analysis/embeddings/backfill`).
- **Segments** (`api/routes/segments.py`, `matcher/segment_match.py`):
  `GET /api/segments?role=vocal|bed` (packed rows, cached per library state,
  gzipped) and `GET /api/segments/{id}/matches` — the scorer's own arithmetic,
  live, exact top-k, with `tune` — the weights the rows were just scored with
  (the cards' Why bar). A pair hidden in the dock is left out here too (`hidden`
  counts them beside `gated`). With a learned model active it is the rule's
  exact top 4 × limit, blended exactly as the stored rows are (§5.8), and the
  best `limit` of those.
- **The overlay** (`GET /api/tracks/{bed}/overlay?vocal=&vs=&bs=&phrase=&offset_bars=`,
  `api/routes/tracks.py`, `matcher/overlay.py`): `placements` (one stored-shape
  row per landing, keyed by `offset_bars` from the library's landing, each
  with `band`, `incoming_phrases`, `window`, `spans` and the listing's playback
  terms), `current`, the bed's sections, downbeats and original phrases, the
  vocal and bed sections, `phrases` (the vocal's phrase options), `view`,
  `stretch`, `tol_ms`, `frame_secs` and `waves` (the waveform route's envelopes
  of the bed, its own vocal and the incoming vocal). Kept per pair key and
  phrase until `overlay_fingerprint` moves — either song's scoring inputs, the
  library's, their stems, sections, phrases, feature rows and sidecars, the
  harmony threshold and Drop-in floors, the active model, and the live scoring
  settings. Served gzipped when the browser asks. `POST /api/studio/session`
  takes `placement: {phrase, offset_bars}`.
- **Discover gaps** (`GET /api/discovery/gaps`) and the
  attribute catalogue (`GET /api/analysis/attributes`).
- **Pair events** (`POST /api/events`, §5.13): always answers 200 with
  `{accepted, dropped}`.
- **A corrected pair as rated** (`GET /api/mashups/as-rated`, §5.14):
  `{as_rated}` — null, or the settings Studio reopens the pair with.
- **Learning** (`api/routes/learning.py`, §5.8): `GET /api/learning` (labels,
  α, active model, last train, history); `POST /api/learning/retrain`,
  `/rollback`, `/activate/{id}`, `/deactivate` (jobs, kind `learn`). Every vocal row
  carries `score_rule` and `model_prob`; an exploration row carries `explore`
  and `explore_reason`.

### 5.13 Implicit pair events

What you *do* with a pair says something a star does not, so it is logged:
`pair_events` holds one row per event, keyed by the pair's four ids, with a
`value` (seconds listened, stars), the `context` it happened in, the
`scorer_version` that ranked it (`heuristic`, or `model:<version>`) and the
`rank_shown`. The learning loop reads them as weak labels (§5.8).

| Event | Written when | `value` |
|---|---|---|
| `shown` | a dock fetch lands — **sampled**: its top 20 rows, each with its rank | — |
| `loop_play` | the player moves off a pair loop that sounded ≥ 3 s | seconds sounded (pauses excluded) |
| `skip` | the same, under 3 s | seconds |
| `expand` | a dock card is opened | — |
| `open_studio` | a pair is sent to Studio | — |
| `render` | a WAV is bounced (Studio); not written while exports are off (§3) | — |
| `fl_export` | an FL session is exported (Studio; the dock's batch, one per pair); as above | — |
| `export` | the dock's Export ▾ writes a pair list, one per pair; as above | — |
| `hide` | a pair is hidden | — |
| `compare` | no longer written (Compare was removed); old rows keep it | — |
| `rate` | a star is set or taken back | stars, 0 = cleared |

Contexts: `dock`, `track_detail`, `studio`, `parts` (Library → Parts),
`match` (Find a match), and `mixes` on old rows.

- **The frontend buffers** (`frontend/src/events.js`): `track()` pushes onto an
  in-memory list (capped at 400), flushed every 5 s with a `keepalive` fetch
  and on `pagehide` / tab hide with `sendBeacon`. Listening time is measured
  in the one place a pair is played (`usePlayer` → `noteListening`). A failed
  post drops its batch.
- **The server never makes it felt** (`api/routes/events.py`): the request
  cleans the batch in memory (`models.clean_pair_events` — a malformed event
  is dropped, never a 400) and returns; the write is a background task after
  the response, and a failed write is logged and swallowed.
- **Retention** (`models.compact_pair_events`, at most every 6 hours, on the
  same background task): raw rows older than 180 days — and the oldest beyond
  500,000, whatever their age — are folded into `pair_event_summary` (per
  pair, event and context: `n`, `n_top5` = how many were shown in the top
  five, `value_sum`, first and last time) and deleted, in one transaction that
  refuses to delete if the summary did not grow by exactly that many rows.
  `scorer_version` and the exact rank do not survive the fold.
- The dock's FL batch exports, and logs, exactly the top N cards on screen: it
  sends the pairs, not the filters.

### 5.14 Studio ratings

A star given in Studio is an ordinary judgement (`pair_feedback`, §7). How the
mashup was set up is saved beside it, and read by one thing: training, which
learns from what you changed (§5.8, `matcher/corrections.py`). `POST /api/mashups/feedback` takes an optional
`mix` with a `rating`; both are written in one transaction, a malformed `mix`
never costs the rating, and the answer's `mix_saved` says which happened.

`studio_ratings` holds one row per rating, appended, with `mix_json` (`v` 1,
cleaned by `models.clean_studio_mix`, built by `frontend/src/studioMix.js`,
read by `models.get_studio_ratings`):

- `lanes[]`: `role` (`vocal`, `bed`, `layer`), `song_id`, `stem`, `bpm`,
  `muted`, and `suggested` and `final` with the same keys: `rate`,
  `semitones`, `offset_sec`, `start_sec` / `end_sec` (the song seconds heard
  inside the loop), `gain`, `eq_low` / `eq_mid` / `eq_high` (dB), `duck_db`,
  `hp_hz`, `lp_hz`, `fade_in`, `fade_out`. A lane nobody suggested has
  `suggested: null`.
- `timing`: the bed's song second under one vocal second, as suggested and as
  rated (`vocal_sec`, `bed_sec_suggested`, `bed_sec`), and the difference as
  `shift_sec` and `shift_beats`: a few ms is a nudge, four beats another bar.
- `suggested_sections` (the armed timing's two), `project_bpm`, `crossfade`.

Taking a rating back stamps `cleared_at` on that pairing's rows; a re-cut moves
their section indexes, or flags `sections_stale`, by the judgements' own rule.

**Opening a corrected pair again** (`GET /api/mashups/as-rated?vocal_song_id=&
inst_song_id=&vocal_section=&inst_section=`, `corrections.as_rated`): the newest
standing correction of the song pair — the same ratings and the same "what
changed" as training reads (§5.8) — whose heard or suggested pairing is the one
being opened, or `as_rated: null`; opened at the suggestion it moved away from,
it yields to any judgement of that pairing given since (a Studio star as
suggested, or one in the pair list). It answers the two sections heard, the
suggested ones, the star, `changed` (`key`, `bar`, `section`), both lanes' final
semitones, the timing's `vocal_sec` / `bed_sec`, and the vocal's heard stretch.
Studio lays the suggestion first, then (`studioMix.asRatedPlacement`) keeps the
vocal where it was laid, moves the bed so `bed_sec` sounds under `vocal_sec`,
sets the keys and loops the vocal stretch you heard (not a whole song: that was
no loop) — unless a lane was moved before the answer came, or the overlay handed
over a landing you chose (`landingMoved`). Levels, EQ and tempo open as
suggested.

---

## 6. Repo map and data model

| Path | Role |
|---|---|
| `config.py` | Paths, weights, gates, the settings layer, live readers (`current_*`) |
| `database/schema.sql` | The whole schema, created in one step on an empty database |
| `database/schema.py` | The migration ledger (`MIGRATIONS`, `PRAGMA user_version`, refuses retired versions 1–6) and `shape()` |
| `database/models.py` | Every query; `get_conn`; `connection()` (the scoped batch transaction); `resolve_audio_path` |
| `database/alignment.py` | allin1, phrases and frame-sidecar storage; allin1 states and skips counted |
| `database/storage.py` | What the library keeps on disk per kind and per track; the analysis-stem prune |
| `database/arrays.py` | The float-array store (`feature_arrays`) |
| `api/server.py` | FastAPI app, routers, health/deps, yt-dlp update, SPA serving with stale-build detection |
| `api/routes/` | `tracks`, `segments`, `playlists`, `jobs`, `analysis`, `mashups`, `discovery`, `crates`, `studio`, `settings`, `prefs`, `events`, `learning` |
| `api/queue_runner.py`, `api/jobs.py`, `api/preview_hydrator.py`, `api/queue_eta.py` | Per-stage worker pools + resume, job registry, playlist preview hydration, ETAs |
| `api/workers/` | `pipeline_worker` + `stages` (the auto-chain); single-stage `download/stems/analysis/structure/reverify` workers behind the per-track buttons; `bulk`, `match`, `hook`, `mixdown`, `session`, `mix_resolve`, `mix_ingest`, `discovery`, `ml`, `learning` (retrain, model switch, the tick); `stem_priority` (partner-aware stems-queue priority) |
| `ingest/` | `soundcloud.py` (yt-dlp metadata + search), `soundcloud_api.py` (**frozen** v2 resolver), `soundcloud_browse.py`, `soundcloud_recommend.py`, `match_score.py`, `sources.py`, `fit_hints.py`, `errors.py` |
| `downloader/download.py` | SoundCloud-first download, verified YouTube fallback, re-verify |
| `stems/` | `separate.py` (htdemucs, four sources + summed instrumental), `demucs_mps.py` (the same Demucs on the Mac's GPU) |
| `mac_gpu/` | `client.py` (the app's side: when it is used, one child, idle exit), `child.py` (the engines; runs under its own environment and imports nothing of the app) |
| `analysis/` | `essentia_groups.py` (the analyser), `ml_models.py` (EffNet heads), `project.py` (payloads → `features`), `allin1_runner.py`, `structure.py` (the cut and per-section measurements), `phrases.py`, `hooks.py`, `quality.py`, `vocals.py`, `analyze.py` (shared tempo/key helpers), `decode.py`, `frames.py`, `registry.py` + `cache.py` (feature groups), `timeseries.py` (sidecars), `essentia_pool.py` (Essentia's child processes), `attributes.py`, `compare.py`, `threads.py` |
| `matcher/` | `match.py`, `sections.py`, `section_score.py`, `original.py` (the bed against the vocal's own instrumental), `patterns.py`, `harmony.py`, `alignment.py`, `phrase_align.py`, `effort.py`, `recipe.py`, `plan.py`, `compat.py`, `dedup.py`, `features.py`, `model_scorer.py`, `corrections.py` (what a Studio rating changed), `learning.py` (labels, ranker, blend, shadow gate, tick), `term_report.py`, `segment_match.py`, `overlay.py` (the ghost-slot overlay: every landing of a placement, priced) |
| `render/` | `dsp.py`, `master.py`, `mixdown.py`, `session.py`, `exports.py` |
| `frontend/src/` | `App.jsx`; `shell/` (`Sidebar` — the rail and `RETIRED_ROUTES`); `components/` (screens; `parts/` — the Library's Parts mode and its dock; `segments/` — the parts table and its filters; `AnalysisPanels.jsx` — the attribute picker, the analyser status; `pairs/pairModel.js`; `ui/primitives.jsx`); `hooks/`; `engine/` (`MashupEngine`, decode, grid); `api.js`, `events.js` (the pair-event buffer), `features.js` (what is switched off: exports), `why.js` (the Why bar), `studioMix.js` (what a Studio rating saves), `theme.js`, `attributes.js`; `public/soundtouch-processor.js` |
| `scripts/` | `bench_one_pass.py` (one pass over a folder, per stage, and the once-per-track check), `bench_allin1_models.py` (ensemble vs a fold), `bench_demucs_device.py` (stem separation on the GPU against the CPU, on one song), `db_report.py` (what the database holds, read-only), `ingest_urls.py` (a library from a list of links), `fetch_essentia_models.py`, `synth_library.py` (a seeded synthetic library with planted drop-in pairs, no audio), `bench_scale.py` (scoring, listing and API cost at 2k / 5k / 10k tracks), `sim_learning.py` (a synthetic listener judging through the dock while the learning loop retrains: NDCG@10 against the rules), `bench_overlay.py` (the overlay's payload cached and uncached, and planted phrase starts against the originals), `sim_import.py` (a batch import replayed on measured stage times: time to the first Drop-in pair, arrival order against partner-aware), `timing_gate_share.py` (the share of section pairings passing the timing gate at 25 / 40 / 60 ms, and stored phrase starts against hand marks; read-only), `storage_report.py` (disk per kind and per track, measured, and projected to another size), `dedup_report.py` (how the EffNet duplicate check splits a library; read-only) |
| `tests/` | pytest suite, including frontend contract tests that read the JSX/CSS; `essentia_fake.py`; `ui/` — Playwright scripts run under Node: `ui_check.cjs` (no truncated text, and the screenshots), `library_perf.cjs` (first rows, filter, sort, scroll), `overlay_perf.cjs` (the overlay's draw time while dragging, and space-to-sound) |

**Tables** (`database/schema.sql`):

- `songs` — metadata, `status`, `last_error`, `variant_cluster`, `track_id`;
  `origin_url` / `origin_duration_secs` (write-once); `audio_provenance` (JSON:
  `{via, url, title, uploader, score, duration_secs, expected_secs}`);
  `metadata_partial`; `pairs_input_at` (a scoring input changed) and
  `scored_at` (this track was scored); `quick_state`; `separation_pipeline`,
  `allin1_state` / `allin1_at` / `allin1_error`.
- `stems` — path, separator tag, quality metrics, `content_hash`.
- `features` — one row per stem: tempo/grid/phase, key, loudness, MFCC,
  spectral, bands, hook window, `analyzer`, and the Essentia extras (`lufs`,
  `true_peak`, `tuning_hz`, `chords_json`, `melody_json`, `tags_json`, …).
- `feature_arrays` — a stem's `beat_times` and `waveform_rms` as float32 BLOBs.
- `analysis_frames` — where each stem's `.npz` sidecar lives.
- `feature_cache` — per content hash and feature group: version, params hash,
  payload. Disposable.
- `sections` — the fallback (and provisional) cut; `sections_allin1` — allin1's;
  `vocal_phrases`; `allin1_analysis`; `allin1_embeddings`.
- `song_bars` — each song's chords, bass and level per bar, for the original
  match (§5.7; migration 14). Disposable.
- `mashup_candidates` — one row per section pair: sub-scores, effort, section
  terms, harmony, alignment, timing, the slot (`score_slot`, its two parts
  and `slot_occupancy`), the original match (`score_original`, `original_*`,
  migration 14), the phrase window and where it plays (`window_vocal_*`, migration
  12, with `effort_downbeat`), `dropin_mask` / `camelot_shift`, engine, scorer +
  model version, `score_rule` (the rule's total) and `model_prob` (the active
  model's probability; `score_total` is their blend, §5.8). Indexed for
  the dock scoped to a side, the library-wide list and one pairing.
- `pair_feedback` (verdict, stars, section indexes, `reasons_json`,
  `sections_stale`, engine, feature snapshot) · `pair_hidden` ·
  `track_excluded` · `pair_notes` · `section_lines`.
- `studio_ratings` (migration 13): the four ids, `rating`, `mix_json`, `engine`,
  `sections_stale`, `cleared_at` — §5.14.
- `pair_events` (the four ids, `event`, `value`, `context`, `scorer_version`,
  `rank_shown`, `created_at`) and `pair_event_summary` (old events folded per
  pair, event and context) — §5.13.
- `models` — every trained model: feature names, metrics, and for the
  learning loop's rankers `kind`, `alpha`, `n_strong`, `n_weak`,
  `auc_strong`, `rule_auc`, `decision`, `activated_at` (rollback reads it).
- `mixes` · `mix_tracks` · `mashup_pairs` · `datasets` · `crates` ·
  `crate_items` · `embeddings` · `analysis_runs` ·
  `app_prefs` (keys: `soundcloud_profile`, `soundcloud_saved_profiles`,
  `attribute_visibility`, `last_score`, `harmony_unsure_below`,
  `dropin_floor`, `learning_state`, `bar_lines_exact`, `library_view`, `filter_presets`).

---

## 7. Load-bearing rules — read before changing code

### Schema and storage

- **A shape change belongs only in `database/schema.py`'s `MIGRATIONS`**, as a
  new numbered migration. `schema.sql` is read only by an empty database. A
  shipped migration is never edited; each is idempotent; none calls
  `executescript` (it commits early and breaks the per-migration transaction).
- **Sets are gone, and a removal backs up first** (migration 11,
  `schema._remove_sets`): the rows are written to
  `<data_dir>/exports/sets_backup_<UTC>.json`, read back and counted, and any
  failure raises so the migration rolls back with the tables in place. A
  migration that drops user data follows the same pattern.
- **Section indexes are a namespace per engine.** The fallback cut's sections
  are numbered from 0, allin1's from `ALLIN1_SECTION_BASE` (1000), and allin1
  segment ids from `ALLIN1_SEGMENT_ID_BASE`. That keeps `pair_feedback`,
  `pair_notes` and `mashup_candidates` keyed the same way for
  both, and a judgement can never name the wrong engine's section.
  `remap_feedback_sections(namespace=…)` re-points only its own engine's sides;
  `get_sections` / `sections_for_songs` / `list_segments` read allin1's sections
  and fall back to the `sections` table for a track allin1 did not cut.
- **The fallback gate and the staleness badge share one definition.**
  `pipeline_worker._wants_essentia_cut` (allin1 produced no sections) and
  `bulk_worker._allin1_covers_sections_sql` mirror each other, and
  `bulk_worker.sections_are_current` is what both the structure stage and the
  Settings badge ask. A predicate that asked only about the `sections` table
  would count every allin1-cut track as needing re-analysis forever. Add the
  next section column to `_SECTION_CURRENT_COLUMNS` or bulk re-analysis silently
  skips it.
- **A stem's features row takes the mix's tempo, grid and key**
  (`stages._STEM_STEPS`, `_FROM_MIX`): the stems run no rhythm group and no key
  panel. Anything that reads a stem's beat grid (the waveform route, hook
  snapping, the FL export) reads the mix's — the stems are sample-aligned. A
  stem's extras are its own measurements only.
- **Change what a feature group returns → bump its version** in
  `analysis/registry.py`. The cache reuses a result while the audio bytes, the
  group version and its `params()` are unchanged, so an edit without a bump is
  never seen by an analysed library. A config value a group reads belongs in its
  `params()`. A "could not measure" result is never stored.
- **Frames choose what is measured, never when.** A bar line, a beat or a
  section edge is stored as the beat's own time; a frame's is 23 ms off at
  worst and the timing gate is 25 (`tests/test_bar_lines.py`).
- **One frame grid.** `timeseries.STEP_SECS` is 2048/44100 — simultaneously
  `TonalExtractor`'s hop and twice the spectral loop's. Change either and the
  matrices misalign silently. `timeseries.write` refuses mismatched frame counts
  or NaNs. A cut from stored frames and one from librosa transforms are
  **different answers**, keyed apart (`hashes["frames"]`).
- **The frames are out of band, so no group version moved.** `frames_out` is a
  side channel; put it in a group's `params()` and the whole tonal and spectral
  cache invalidates for nothing. The f0 curve is added to a sidecar only inside
  the write the tonal/spectral steps already triggered — on its own it would
  replace a good sidecar with an f0-only one.
- **`features` core columns belong to one analyser: Essentia.** The matcher
  ranks them against the library, so nothing may write a librosa row: where
  Essentia does not import, analysis is refused (`stages.require_analyzer`),
  and an incomplete Essentia result fails the stem instead of being patched.
  Extras are always written by `update_features_extras`.
- **`feature_arrays` is the only writer of the beat grid and waveform**;
  `upsert_features` pops them into it.
- **A pair is keyed by its four ids, never by `candidate.id`**:
  `score_all_pairs` truncates `mashup_candidates`. `pairModel.js`
  `keyOf`/`feedbackKey`, `ux_pair_feedback_section` and
  `pair_notes` all use the same key (`COALESCE`d sections). Many pairs' live
  rows are looked up in ONE query (`candidates_for_pairs`).
- **`pair_feedback` is irreplaceable user input.** Its unique key includes the
  section indexes; any migration must copy, count and refuse to drop the
  original on a short copy. Every write of `sections` goes through
  `replace_sections`, which remaps or flags the judgements in the same
  transaction; `relabel_sections` is the one exception (labels only).
- **One path takes a judgement away** — `delete_pair_feedback`, which deletes
  the whole row (and its reasons). Its `WHERE` mirrors the unique index,
  `COALESCE` included. Sending `rating: null` does **not** clear.
- **One timed loop** (`events.noteListening`): only the app player calls it.
  A new surface plays pairs through that player; one with its own engine would
  need a slot of its own, or it closes the player's loop.
- **A pair event is never felt, and never a judgement** (§5.13). The request
  path of `POST /api/events` opens no connection; nothing in
  `frontend/src/events.js` throws, awaits, toasts or imports, and no caller
  reads what it returns. A `rate` or `hide` event is a log line beside the
  `pair_feedback` / `pair_hidden` row its own route wrote — events never write
  either. The learning loop reads them as weak labels only (§5.8); a verdict
  on the same pairing always overrides them. Event and context names are stored and learned from, so, like
  verdicts, they are added to and never renamed (`models.PAIR_EVENTS`,
  `PAIR_EVENT_CONTEXTS`; a test pins the frontend's to them). `compare` and
  `mixes` outlived their screens for that reason.
- **Stars sit beside the verdict**: 5,4 → love · 3 → ok · 2,1 → no.
  **Do not repoint training at `rating`**, and never rename a verdict or a
  reason key (`models.FEEDBACK_REASONS` ≡ `pairModel.VERDICT_REASONS`).
  Ratings record their engine and pipeline; no caller passes either.
- **A Studio rating's settings are append-only** (§5.14): `studio_ratings` rows
  are written in the judgement's own transaction, marked when it is taken back
  and moved with it on a re-cut, never edited or deleted. Their names are
  stored, so add to `models.STUDIO_LANE_SETTINGS`, never rename one
  (`studioMix.js` is pinned to it), and `matcher/corrections.py` is their one reader in `matcher/`: it feeds
  training, and tells Studio how to reopen a corrected pair (`as_rated`, read
  by one route); never a rule score, and it never writes.
- **`origin_url` / `origin_duration_secs` are write-once** (only
  `set_song_origin` rewrites them); the substitute check reads
  `origin_duration_secs`, never `duration_secs`.
- **One substitute gate**: `match_score.assess_substitute` for the download
  fallback and the "Wrong audio?" picker. A `manual` or `confirmed` provenance is
  the user's call, pinned to its `url`.
- **A metadata backfill must never go through `upsert_song`**: its
  `ON CONFLICT` sets `status = queued` and would rewind an analysed track
  through download → Demucs → analysis. `update_song_metadata` is the one
  writer of descriptive columns; `upsert_song` only ever *improves* genre,
  plays, likes, thumbnail, ids.
- **NULL is unmeasured, never zero.** `alignment_offset` is `None` without a
  grid; `section_class = unknown` means no stem.
- **Section names never rank a pair** (owner's decision, 2026-12-30). No
  scoring term, tie-break or shortlist may prefer a combination of labels, or
  stand in for one: rewarding a bed for having been sung over, charging a bed
  for being longer than the vocal, or gating a 4-bar phrase out of a 32-bar
  drop each kept drops and breakdowns out of the list. `config.SECTION_NAME_TERMS`
  weigh 0 even when an old `settings.json` holds a weight; a test scores every
  combination alike.
- **`SECTION_PAIR_COLUMNS` is the tuple that binds.** Forget a new term there
  and it is discarded on every write. `score_section_pair` deliberately does not
  call `section_terms` (hot loop); a test pins the two copies together.
- **A term that needs the placement follows the timing score, not
  `score_section_pair`.** `score_slot` reads where the pair landed, so it is
  computed once per placed pairing (`sections.slot_terms`), as
  `score_original` is by `sections.place_pair`, and both are blended after the
  timing blend by `sections.placed_fit` — which `_timed_section_pairs`,
  `segment_match.rank_partners` and the overlay all call (a test
  deletes stored rows and checks Segments recomputes them to the digit). Its
  columns are in `SECTION_PAIR_COLUMNS` (`models.SLOT_COLUMNS`), its ceiling
  in `_score_pruned`, its row in the term report.
- **Drop-in has one definition: `matcher/compat.py`.** `dropin` (the card) and
  `dropin_sql` (the filter and the order keys) read the same stored
  `dropin_mask`, the same transpose (`bed_shift` ≡ `bed_shift_sql`) and the
  same floors (`dropin_floor`); a test compares them row for row with sure and
  unsure harmony both present. `camelot_compatible` is also the Library's
  `8A~` (`theme.compatibleKeys`), pinned over all 24 × 24 keys. The frontend
  never computes either. The songs' half of the rule — the tempo bit and the
  keys at the pair's transpose — is `dropin_songs_sql`, which `dropin_sql`
  is built from and the stems queue's priority reads on provisional rows
  (`api/workers/stem_priority.py`); a test pins `dropin_sql` = songs' half ∧
  timing ∧ the kind's floor over every mask, shift, fit and slot.
- **The Drop-in bonus is an order key, never a stored score**, and each
  floor is a sample of the library, never a percentile of the table (the table
  is the top slice, so its own 70th percentile is far above the library's).
- **Nothing in the section search reads settings.** `score_all_pairs` reads
  weights and patterns once and passes them down; a settings read in that loop
  made a 204-track re-score take an hour.
- **A speed-up in the scorer is pinned to the slow path it replaced**
  (`tests/test_score_scale.py`). `phrase_align.place_cached` must return
  `place`'s dict to the last bit; `sections._score_statics` is the one copy of
  `score_section_pair`'s arithmetic; `match._TopRows` must keep what the
  in-order heap kept. Change `place` or a scoring term and the cached path
  changes with it, in the same commit.
- **A ceiling may be loose, never low** (`match._score_pruned`). A pruned run
  skips a song pair whose ceiling is under the cut, so anything that can raise
  a row's total — a new section term, a new way the key term or the effort is
  re-priced after the section search — must raise the ceiling too, or the run
  silently drops rows a full pricing keeps. A section term other than
  voice is taken at 1, so one that can exceed 1 needs its own bound.
- **The run's per-section cache is keyed by object identity** (`timing["_cache"]`,
  `segment_match._Snapshot.cache`): it holds each section dict beside what it
  derived, and lives exactly as long as the sections it was built from. Never
  share one across runs or mutate a section while one is alive.
- **Exploration is an insertion, not an order term** (§5.8). Its rows are
  added beside the ranked page and labelled; the ranked rows and their order
  are exactly the listing's, and the frontend's next offset counts only them.
  An exploration rule that replaced or re-ordered rows would need the
  bounded-listing check below.
- **A computed listing order must be bounded by `score_total`.**
  `_bounded_listing` leaves rows under a score out and proves they could not
  have ranked higher. A new order, or a new term in an order expression, that
  can lift a low-scoring row above a high one (another bonus, a different
  tier rule) needs its own exactness check there, or the library-wide dock
  silently drops rows. A scoped list is never bounded (its index range is
  already small).
- **`score_percentile` has two readers of one definition**: the listing
  (`models.CandidateRanks`) and Segments (`segment_match._percent_rank`) both
  compute SQL's `PERCENT_RANK`. The ranks are rebuilt when the table's row
  count, newest id or sum of totals moves; a writer that rewrites
  `inst_energy` alone, in place, would have to clear `models._RANKS_CACHE`.

### Learning (§5.8)

- **One blend, one writer.** `learning.blend` is the formula;
  `learning.blend_table` is the only writer of a blended `score_total`;
  Segments blends its live rows with the same `Blender` (a test checks a live
  row equals its stored twin with a model active). `score_rule` is always the
  rule's own total and never holds a blend; with no model or α = 0,
  `score_total` = `score_rule` to the bit.
- **The rule picks the rows; the model re-orders them.** Nothing the model
  says changes the gate, the pruned run's ceilings, the cap or the reserve —
  that is what lets a pruned run stay pruned with a model active. A model that
  should reach rows the rule dropped needs its own ceiling in
  `_score_pruned` first.
- **A model reaches the ranking only through the shadow gate or a click.**
  `train` activates only when the candidate is at least the active model on
  the verdicts that model never saw (its recorded AUC until there are enough
  of them), or the rule's with none active, and ≥ the rule's on all verdicts; `activate`, `rollback` and `deactivate` are the user's.
  Every activation re-blends the stored table; the Segments fingerprint
  includes the active model.
- **Training reads `verdict`** (`STRONG_LABELS`), never `rating`.
- **`pair_features` holds no section name**, one-hot or as `score_label`
  (§7, *Section names never rank a pair*). A new feature goes at the end of
  `FEATURE_NAMES`; any change to the list retires the active model until the
  next retrain, which `retrain_due` asks for once. Its row terms are read off
  the scored row (stored, live, or priced as heard in Studio), never
  re-derived, and the Drop-in feature is `compat.dropin` itself.
- **The retrain never runs beside the pipeline.** `learning.pipeline_idle`
  is the gate; a new job kind that means "the machine is busy" goes in
  `learning._BUSY_KINDS`.

### Pipeline and scoring

- **Structure ends the pipeline job; allin1 is a job of its own.** `run_stage`
  finishes the job after the structure stage, whatever it found:
  `detect_sections` falls back to the track BPM, so a section it could not
  measure would otherwise re-queue the track for its own stage for ever. It
  then queues allin1 by setting `allin1_state = 'queued'` and enqueueing a
  backfill-priority job (`_queue_allin1_refinement`); `next_stage` routes a
  `queued` track straight to allin1 before asking about sections, and
  `queue_runner.resume_pending` re-enqueues `queued` tracks after a restart.
  A track's first pairs therefore never wait for allin1. Every stage in
  `pipeline_worker.STAGES` needs a queue and worker count in
  `api/queue_runner.py`, a gate in `stages._STAGE_GATES`, a pool in
  `api/routes/jobs._POOL_OF` and `api/queue_eta.POOL_OF`/`POOL_GROUPS`, a card in
  `QueueScreen.POOLS`, and its place in `useQueue.js` `STAGES` (pinned by a test).
- **A track is scored once per set of inputs** — provisionally after the quick
  tier, after its first cut, and again after allin1 (whose writes bump
  `pairs_input_at`). `_wants_scoring` is
  `pairs_input_at > scored_at` OR "analysed and still carrying provisional
  rows" (both stamps are `datetime('now')` and can tie). **A per-track run never
  stands in for Score library**: it never writes `app_prefs.last_score`, so the
  dock's "N changed" stays honest.
- **Every writer of a scoring input bumps `songs.pairs_input_at`**
  (`models.mark_pairs_input`): `upsert_features`, `update_features_manual`,
  `replace_sections`, the beat-phase route. `last_score` is written only when a
  full run finishes.
- **The timing gate lives in the section search**
  (`sections._timed_section_pairs`) and reaches every path that builds
  pairings — the library run, `score_pair`, the plan, Segments, the FL export —
  through `match.run_engine` / `timing_for`.
- **Segments' live ranking is the scorer, not a copy of it**
  (`matcher/segment_match.py`): a new term in `score_all_pairs` must be added
  there too; a test checks every stored pairing's total comes back identical.
  Its caches are keyed by `_fingerprint` — a new input must be in it.
- **One placement, played one way: `phrase_align.play_spans`.** The docks'
  loop, Studio's highlight, the overlay and the FL session start
  — and, with its phrase window, stop — a placed pairing's part there. In
  Studio that is a highlight over two whole songs, never a trim
  (`MixStudio.placementFor` → `loop`, `wholeSong`), and what loops under it is
  sample for sample the span the other surfaces play. A
  window is a stretch of the placement (`best_window` takes the bed bar the
  placement puts under each vocal bar), never a second alignment; a new consumer reads the row's
  `vocal_play_start` / `bed_play_start`, never its own sum. A session treats a
  trim at the span as the placement (so it is not snapped to a downbeat).
- **The overlay is the scorer, not a copy of it** (`matcher/overlay.py`). It
  forces a landing through `phrase_align.place` and prices it with the section
  search's own functions on `match.pair_context` — the context `score_pair`
  is built from; a new section term, or a change to the timing or slot blend,
  reaches it through those, and `tests/test_overlay.py` checks the library's
  landing against `score_pair`'s stored row column for column. Its cache is
  keyed by `tracks.overlay_fingerprint`: a new input must be in it. A
  placement handed back from the browser is re-priced from `{phrase,
  offset_bars}`, never taken as seconds.
- **One transpose per pair: `matcher/recipe.bed_shift`.** Anything that sets a
  bed's semitones reads `semitone_shift` from the listing, a timing option's own
  `semitone_shift`, or `bed_shift` — never a fresh Camelot sum.
- **One tempo per pair, and it is the grid's.** The stored BPM is
  `analyze.fitted_bpm` over the beats (`essentia.rhythm`), so it is the tempo of
  the grid stored beside it; a raw estimator value would put its own error into
  the drift the 25 ms timing gate measures over a 60 s overlap. The full-mix map
  `_with_full_bpm` reads has ONE builder, `match._full_by_song`, which also
  swaps in the tempo of allin1's beats where it cut the track (never its
  reported, whole-number `bpm`) — the library run,
  `score_pair` and Segments all call it, or two of them would
  conform on different tempi. It moves the BPM only, and a disagreement over
  ±6 % is left alone.
- **`confidence_tier` and `compat` have one definition: `matcher/compat.py`**;
  the frontend never computes a tier (`theme.js` `TIERS` only names and colours
  them, pinned equal). A new consumer of pair rows goes through
  `mashups._with_playback_terms`.
- **The duplicate check's audio is the EffNet embedding** (`dedup._audio_agrees`,
  §5.6), never the mean MFCC; `rebuild_variant_clusters` and
  `assign_variant_cluster` both read it through `attach_embeddings`, or the
  two would disagree.
- **A variant cluster lives inside one normalised-title group** — that is what
  makes `assign_variant_cluster` equal a full rebuild. A new writer of
  `variant_cluster` goes through one of the two.
- **The per-song cap never counts the scoped track**, or every scoped dock ends
  at three pairs.
- **A job's ETA and sentence come from `api/queue_eta.py`**, which swallows
  every failure into `eta_secs: null` — it runs inside the poll every screen
  makes.
- **`build` is not aliased to `breakdown`** in `matcher/patterns.py`.
- `matcher/plan.py` imports `top_section_pairs` inside the function (a
  module-level import is circular).

### Studio and frontend

- **Studio is the audition and sketch surface; the track is finished in the
  DAW.** Every lane control renders server-side with the browser's maths
  (`MashupEngine` `EQ_BANDS` / `DUCK_*` ≡ `render/dsp.py`, test-pinned). A new
  lane control goes in `LANE_KEYS`, the engine's `setVoice`/`updateVoiceParams`,
  the mixdown clip and `render/session.LANE_KEYS` together, or snapshots, undo,
  the WAV or the FL folder silently drop it.
- **Exports are hidden, not removed** (`features.js` `EXPORTS_ON`): every
  button that writes a mashup to a file sits behind it, and the export events
  stay in `models.PAIR_EVENTS` and `learning.BUILD_EVENTS`, so events already
  logged keep teaching. Opening Studio carries the same weak-label weight, so
  the loop loses no kind of signal while they are off.
- **Studio's lane gain is linear**; the panel prints `20·log10(gain)` dB.
- **Studio's lane tempo is the full mix's** (`laneBpmFor`), as everywhere else.
- **Studio's WAV export sends the trim start as the offset**; `HEADER_W = 150`
  must equal `.studio-grid`'s first column (test-enforced).
- **Under a loop, every engine voice loops natively** (`_loopImage`); never let
  a looped voice "play once".
- **One nudge** (`MixStudio.nudgeMs`) feeds the chip, the bed card's Offset knob
  and "edited"; beats + ms text is `recipe.nudge_text` ≡ `pairModel.nudgeText`.
- **One player at App scope** (`hooks/usePlayer.js`); a section is a loop
  window on a whole-file source (absolute song seconds; `sectionPlaying` and
  `armedKey` are derived, never stored).
- **The structure strip has one axis: time** (never `bar_count`).
- **A dock card is a song pair; what it acts on is the pairing it shows.**
  Identity that survives a step is `pairModel.pairKey`; anything about one
  pairing is `keyOf`.
- **The dock's orders and filters are the server's**; the browser never sorts or
  filters a page itself, bar the tier chips and a typed tempo range. An
  unmeasured term (`SECTION_TERM_ORDERS`, API only) sorts last.
- **The Library view is keyed by column id**, and the table is virtualised on
  fixed two-line 44 px rows (`TrackTable.ROW_H` ≡ `.tt-row`'s height; the parts
  table reuses the row, `SegmentTable.ROW_H`). Change the row and both
  constants and their contract tests together.
- **The Library payload is kept by `data_version`, never a timestamp**
  (`tracks.library_payload`): many writers stamp no time. Anything new the
  route reads must come from the database, or the cache must key on it too.
- **The Why bar explains with the server's arithmetic, never its own**
  (`frontend/src/why.js`): a new term in the rule's total
  (`match._apply_section_fit`, `sections.slot_fit`) changes `why.js` and
  `mashups.tune_base` in the same commit, or its parts stop adding up to the
  score (`tests/test_why_bar.py`).
- **One filter language** (`useLibraryFilters.parseQuery`): the Library, the
  parts tables and the dock read the same parser. A new word goes there, with
  where it applies (`PAIR_TOKENS`); a surface that cannot answer a word says
  so in its preview, never ignores it. A quoted word is literal: it keeps its
  quotes in the left-over text (so pinning re-reads it as text) and every
  matcher reads that text through `searchText`, never raw.
- **No text is cut off.** A label, pill, card line or menu item wraps or
  grows. A new clip goes in `tests/ui/ui_check.cjs`'s `EXEMPT` with the hover /
  focus fallback that shows the whole text.
- **Retired tabs redirect** (`Sidebar.RETIRED_ROUTES`): a route that leaves the
  rail gets an entry there, so old links and ⌘K land somewhere.
- **Dark only, one token set.** No light theme, no second `:root`; a new
  colour is a token that passes AA on every surface (`test_visual_refresh.py`).
- **Attributes are defined once**, in `analysis/attributes.py`.
- **Filtering never fetches**; library, judgements and groups are fetched once
  in `App.jsx`; a hidden pane must not own the keyboard.
- **"Running" is a stage record, not job status**; `/queue` and `/membership`
  routes are declared before their `/{id}` siblings.
- Every `className` the player bar writes must exist in `styles.css`.

### SoundCloud

- **`ingest/soundcloud_api.py` keeps a zero-line diff**: it holds the
  anonymous `client_id` scrape everything in Discover rests on;
  `soundcloud_browse.py` imports from it, never the reverse
  (test-enforced). Both share one scraped `client_id` — hence the throttle,
  backoff and breaker; if the breaker trips, lower `MAX_SEEDS`, never the
  interval.
- **The frontend never calls api-v2** (no file under `frontend/src` may mention
  `api-v2`, `client_id` or `transcodings`; test-enforced). Previews use the
  embed widget, a fresh iframe per play.
- Crate membership is its own endpoint; `ingest/` does not import `database`.

### Operations

- **Never hold an open write transaction across a call that opens its own
  connection.** SQLite has one writer; every `models` helper opens, commits and
  closes its own connection. Open → execute → commit → close, per write.
- **`models.connection()` is the one sanctioned batch transaction**: helpers
  given `conn=` never open or commit; nothing inside the block opens its own
  connection, and anything that enqueues work goes after the commit
  (`tests/test_ingest_dedup.py` checks `ingest_rows` with `ast`).
- **Everything slow is a job, and "slow" scales with the library.**
- **Every CPU stage computes inside the one core budget**
  (`analysis/threads.hold`, size = the machine's cores): Demucs
  (`separate.demucs_threads`: `DEMUCS_THREADS`, or 2 on the Mac's GPU), allin1 (`ALLIN1_THREADS`), the analysis, quick and
  structure runs (a worker's cap) and scoring (one). A new CPU-heavy step
  takes its share inside its gate, after any lock it waits on, and only
  around the compute; a nested hold on the same thread is free, so a stage
  may call a scorer. The queue is FIFO: never add a hold that waits on
  another resource while holding cores. `check()` runs at startup; its
  warnings reach the Queue (`GET /api/jobs/queue` → `threads`).
- **A stems-queue promotion only ever raises an import**
  (`stem_priority.promote_for_stems`): a job not at `PRIORITY_INGEST` — a
  button, a selection, a backfill — is left alone, and the bands stay
  strictly between `PRIORITY_PREFETCH` and `PRIORITY_INGEST`.
- **A child process measures and nothing else** (`analysis/essentia_pool.py`).
  `essentia_groups.compute_steps` opens no database and reads no cache; the
  parent looks up, stores and writes. A child inherits the environment and
  `settings.json`, not anything changed in the server's memory, so whatever a
  group reads must come from one of those or be passed in.
- **`mac_gpu/child.py` imports nothing of the app**: it runs under another
  environment, whose librosa and numba the app's pins refuse. Its engine is not
  in the cache key, because it is held to today's bar lines (within 10 ms) and
  labels; a port or version that is not must move `allin1.analysis`' version.
- **An allin1 skip never costs a usable section**
  (`stages.allin1_cannot_help`): skip only when both playback stems are
  measured and both are under `stem_quality_min`; unmeasured is never bad.
  The reason is a stable `allin1_error` prefix (`alignment.ALLIN1_SKIP_*`)
  because the Queue counts by it.
- **Never pass `db_path=None` to a `models` helper** — the default applies only
  when the argument is omitted.
- **Run the whole suite in one invocation** from the repo root (~20 files reload
  `config` → `database.models` → routes; the order is load-bearing).
- **Always pass `encoding="utf-8"`** to `read_text`/`write_text`.
- Degrade, don't 500. Audio routes serve HTTP 206 ranges.

---

## 8. Tests and CI

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q          # from the repo root, one invocation
cd frontend && npm run build
```

- **Essentia in tests.** Every test runs against `tests/essentia_fake.py`, a
  librosa-backed stand-in that answers in Essentia's payload shape (installed
  by `tests/conftest.py`), so the suite measures real synthetic audio on any OS.
  Tests marked `@pytest.mark.real_essentia` run the real analyser; they skip
  where Essentia does not import, and on the Linux CI leg
  (`MASHUP_REQUIRE_ESSENTIA=1`) a missing Essentia is a failure.
- allin1 is faked at its one seam (`allin1_runner.run`); Demucs is never run.
- `conftest.py` also switches model downloads off, keeps the reachability probe
  offline, and pins `MASHUP_STRETCH=librosa` (renders exact and
  ffmpeg-independent).
- **Frontend contracts** (player bar, structure strip, Studio geometry,
  filters, shell, pair dock, track detail…) are pinned by Python tests that read
  the JSX and CSS — there is no JS test runner.
- **Golden pairs** (`tests/test_golden_pairs.py`): designed vocals and beds a
  producer would judge without hesitation, scored through the real scorer and
  listing route. `pair_auc`, `rule_pass` and `label_accuracy` each have a floor
  in the fixture; a change may not drop below it.
- **CI** (`.github/workflows/ci.yml`): the whole suite on Ubuntu (with real
  Essentia) and Windows (fake only), Python 3.12, CPU torch, numpy 1.x asserted;
  plus the frontend build.

**Benchmarks** (not in the suite; they need Docker, Demucs, Essentia, allin1
and your audio; each writes under `<data_dir>/bench/`):

```bash
python scripts/bench_one_pass.py --sample 5                               # five of your songs, one command
docker compose exec app python scripts/bench_one_pass.py /data/incoming   # per stage, once-per-track check
docker compose exec app python scripts/bench_allin1_models.py --auto 10   # ensemble vs a single fold
docker compose exec app python scripts/db_report.py                       # what the database holds
```

`bench_one_pass.py --sample N` times N of your own songs on this machine: it
links them into a temporary library, reports the chip, the engines that can run
and the seconds per stage, and deletes it; your library is never opened.
With a folder instead, `bench_one_pass.py` registers its audio in place, runs every track
through the pipeline, and reports per stage the runs, median ms, real-time
factor and peak MB, the sidecar storage, and a **Findings** section naming any
stage that ran more than once on a track. `bench_allin1_models.py` separates
once per track, hands the same four sources to every checkpoint, and reports
downbeat agreement (within 25/40/70 ms, off by a beat), boundary F and label
agreement against the ensemble; the fold default holds only at off-phase
0, within-25 ms ≥ 0.95, boundary F ±0.5 s ≥ 0.9 and labels ≥ 0.9.

**Scale, on a synthetic library** (no Docker, audio or Essentia needed):

```bash
python scripts/bench_scale.py                                        # 2k / 5k / 10k tracks
python scripts/synth_library.py --tracks 10000 --out /tmp/synth10k   # only the library
```

`synth_library.py` writes a fresh database of N tracks as the pipeline would
leave them — both section cuts, allin1 grids, vocal phrases, stage timings,
no audio — deterministic by seed, in its own folder (it prints the three
`MASHUP_*` paths to point the app at it). A share of tracks has no allin1 cut
and a share has a wandering tempo, and it plants **drop-in pairs** (bed in the
vocal's key or one Camelot step away, within 2 % of its tempo, with a chorus
it originally sang over, the same length, phrases on the same bars), listed in
`synth_manifest.json` so a ranking change can be measured against them. Its
allin1 tracks answer as allin1 does: times on 10 ms frames and a whole-number
BPM (libraries built before 2027-01-02 held an exact one, which hid what the
rounding did).

`bench_scale.py` builds one per size in a child process bound to its own paths
and reports per-track scoring, the full Score library (wall time, peak memory
and how many of the gated song pairs it had to price), the dock listing,
Segments, the Library payload and event ingestion, to
`<data_dir>/bench/scale/bench_scale.{json,md}`. The full run is always
executed unless `--full-score-budget` is given and pricing every pair (per-track
seconds × tracks ÷ 2, an upper bound on a pruned run) is estimated over it;
then it is printed as that estimate, and the listing is timed over a
candidates table padded to the size a full run would leave.

The baseline (2026-11-16, 4-core VM, Python 3.12, synthetic — every later
change to scoring or listing is compared with this):

| | 500 | 2,000 | 5,000 | 10,000 tracks |
|---|---|---|---|---|
| Score one track, mean (min–max) | 2.4 s (1.0–3.8) | 10.9 s (6.7–14.4) | 26.9 s (10.2–37.1) | 58.8 s (24.8–79.0) |
| Score library | **454 s measured**, peak 1.27 GB | ~3.0 h ± 0.3 est. | ~18.7 h ± 2.5 est. | ~81.6 h ± 10.7 est. |
| Dock listing, library-wide p50 / p95 | 1.58 / 1.73 s | 1.18 / 1.40 s | 1.26 / 1.58 s | 1.34 / 1.58 s |
| Dock listing, scoped p50 / p95 | 1.54 / 1.66 s | 1.21 / 1.37 s | 1.31 / 1.46 s | 1.29 / 1.55 s |
| `GET /api/segments` bed side, cold · size (gzip) | 0.6 s · 0.9 MB (0.2) | 1.1 s · 3.6 MB (0.8) | 2.3 s · 8.9 MB (2.0) | 4.6 s · 17.8 MB (3.9) |
| Segment matches, vocal lead p50 / p95 | 1.79 / 1.98 s | 1.62 / 1.91 s | 0.89 / 3.06 s | 1.59 / 6.45 s |
| Segment matches, first call (snapshot) | 2.5 s | 3.9 s | 10.3 s | 15.2 s |
| `GET /api/tracks` p50 · size (gzip) | 0.67 s · 1.9 MB (0.2) | 1.07 s · 7.4 MB (0.7) | 2.11 s · 18.5 MB (1.8) | 3.98 s · 36.9 MB (3.5) |
| `POST /api/events` request path p95 | 0.04 ms | 0.09 ms | 0.06 ms | 0.06 ms |
| Database per 100,000 events | 12.1 MB | 12.1 MB | 12.1 MB | 12.1 MB |

**After Phase 1** (2026-11-17/18, the same VM, synthetic; the slot, Drop-in,
the pruned run, each track's reserved partners, the bounded listing):

| | 500 | 2,000 | 5,000 | 10,000 tracks |
|---|---|---|---|---|
| Score one track, mean (min–max) | 0.97 s (0.31–1.57) | 4.7 s (3.0–6.1) | 10.7 s (3.8–15.2) | 26.8 s (11.4–36.5) |
| Score library, measured | 147 s, peak 1.01 GB | 595 s, peak 1.61 GB | 2,877 s, peak 2.27 GB † | **4,531 s**, peak 3.52 GB |
| Song pairs priced, of those gated | 100,656 of 112,770 | 451,011 of 1.84 M | 2.10 M of 11.3 M † | 3.33 M of 45.7 M |
| Dock listing, library-wide p50 | 117 ms | 175 ms | 131 ms | 125 ms |
| Dock listing, scoped p50 | 78 ms | 64 ms | 89 ms | 83 ms |
| Dock route, default order ("Best in library") p50 | 122 ms | 135 ms | 183 ms | 140 ms |
| Segment matches, vocal lead p50 / p95 | 0.18 / 0.28 s | 0.42 / 0.63 s | 0.73 / 2.16 s | 1.41 / 3.92 s |
| Segment matches, first call (snapshot) | 0.8 s | 3.0 s | 7.8 s | 15.3 s |
| `GET /api/tracks` p50 · size (gzip) | 0.46 s · 1.9 MB (0.2) | 0.86 s · 7.4 MB (0.7) | 2.14 s · 18.5 MB (1.8) | 4.35 s · 37.1 MB (3.6) |

† 5,000 tracks was measured with the first, exact version of the reserve
(it certified each track's best partners; 858,080 of those pairs were priced
for it). Its re-time with the bounded search was lost to two container
restarts. The search only prices fewer pairs (at 2,000 tracks: 611 s → 595 s),
so read it as an upper bound.

The dock rows are timed with `models.get_candidates_enriched` (the baseline's
call) and through the route, over the table a full run leaves (267,000 to
481,000 rows: the cap plus each track's reserved partners). `GET /api/tracks`,
`GET /api/segments` and Segments' first call were not Phase 1's work and did
not move.

Read the baseline with it: its listing rows are over 200,000–267,000 candidate rows (the
`max_candidate_rows` cap); the 500-track estimate read 610 ± 98 s against the
454 s measured, so the larger estimates lean high; one track's scoring cost
varies several-fold with what it is (an instrumental plays one role, an
unusual tempo passes the gate rarely). The event write itself (2.5–3.5 ms p50,
after the response) added at most 1.1 ms p95 to a concurrent read and
1.4–2.1 ms to a concurrent write at ten batches a second — fifty times what a
browser sends.

---

**The learning loop** (§5.8; synthetic, no Docker or audio):

```bash
python scripts/sim_learning.py --tracks 500 --judgements 200 --every 20   # criterion 2.1
python scripts/bench_learning.py --library <scored synthetic library> \
    --strong 500 --weak 20000 --out /tmp/bench_learning                  # criterion 2.3
```

`sim_learning.py` builds (or copies, `--library`) a scored synthetic library
and lets a synthetic listener — Drop-ins and beds as loud as the vocal's own
section liked (`--studio learn`: and transposes undone in Studio), a little of
the rule's score, noise on every verdict — judge 200 pairs from the live dock
(exploration included), logging `shown`, loops, skips and Studio opens; at
every checkpoint the loop retrains through the shadow gate, and NDCG@10 on
held-out vocals compares the blended order with the rule's.
`bench_learning.py` plants verdicts and weak-label events on a copy of a
scored library and times a retrain (labels, features, grouped CV of the ranker
and the logistic baseline, calibration) and the re-blend of every stored row.

Phase 2 (2026-11-18, the same VM, synthetic):

| | Measured |
|---|---|
| Zero verdicts: Score library vs Phase 1's code on the same library | every column of every row identical — 267,227 rows at 500 tracks, 406,353 at 2,000 (table hash, `score_rule` / `model_prob` aside) |
| Retrain, 10,000 tracks, 500 verdicts + 20,000 weak labels, 4 cores | **26.3 s** (features 19.7 s; 20,672 rows fitted) |
| Re-blend every stored row (10,000 tracks, 280,903 vocal rows) | 108 s — a job after an activation; Score library adds it to its own run |
| Simulated listener, 500 tracks, 200 verdicts, NDCG@10 on 115 held-out vocals | rules 0.521; blended 0.661 at 20 verdicts, 0.925 at 60, 0.931 at 200 — never below the rules |
| The same, a noisier listener (verdict noise 0.4, not 0.15) | blended 0.571 at 20, 0.904 at 40, 0.889 at 200 |

Read it with: the simulated taste (Drop-ins, breakdown beds; section
names were still features then) is built from
terms the model sees as features, so a held-out AUC near 1.0 is the
easy case; a real listener's taste is not. With 500 random verdicts the
10k benchmark's ranker reached AUC 0.545 against the logistic baseline's
0.576 — that taste was mostly a coin. The quantile cut before the booster
(`learning.QuantizedHGB`) is what brought a fit from ~10 s to ~1 s:
scikit-learn's weighted binning was 90 % of it.

**Studio corrections** (§5.8; 2026-12-31, the same VM; a 200-track synthetic
library with a bar table per song, 120 verdicts). The listener wants beds as
loud as the vocal's own and in their own key, and puts a transposed pair they
would otherwise love back into its key in Studio, then rates it five. NDCG@10 on
held-out vocals, mean of four listeners (lowest of the four):

| Verdicts | Rules | Only the star is read | The correction is read (as shipped) |
|---|---|---|---|
| 20 | 0.549 | 0.619 (0.535) | 0.770 (0.535) |
| 40 | 0.549 | 0.821 (0.786) | 0.909 (0.774) |
| 120 | 0.549 | 0.780 (0.760) | 0.946 (0.902) |

Reading only the star teaches that the transposed version was loved, so more
verdicts make it worse. Without Studio, two listeners who like Drop-ins and beds
as loud as the vocal's own reach 0.937 at 120 against the rules' 0.432, with no
section name among the features. Pricing a corrected mashup as heard costs
about 17 ms at each retrain, and a retrain here took under 5 s. The listener is synthetic and likes
exactly what the features measure: a real one is harder.


**The Library and the dock in a browser** (Phase 3; the served bundle,
Playwright under Node, no audio needed):

```bash
node tests/ui/library_perf.cjs http://localhost:8000 3        # first rows, filter, sort, scroll
node tests/ui/ui_check.cjs http://localhost:8000 /tmp/shots   # no truncated text + a PNG per screen
```

Phase 3 (2026-11-20, the same VM; 10,000 synthetic tracks with the candidates
table padded to 481,000 rows, as `bench_scale.py` does):

| | Measured |
|---|---|
| `GET /api/tracks`, 10,000 tracks | 2.5 ms and 3.5 MB gzipped once kept (it was 4.35 s and 37 MB); a rebuild after a write is ~3.7 s, done at server start and after a commit |
| Library first rows after navigation | 930 / 675 / 743 ms (three loads) |
| Library filter (5 queries) / sort (5 headers), median | 11 ms / 36 ms |
| Scrolling 10,000 rows, 3 s at 120 px a frame | 181 frames, 1 over 25 ms (33 ms worst), 34 rows in the DOM |
| Clipped text, 13 screens × 2 viewports (re-run 2026-12-30, 120 synthetic tracks) | 0 outside `EXEMPT` (253 before the fixes) |

**Track detail's overlay** (Phase 4; synthetic, no Docker needed — the
audition needs stems on disk):

```bash
python scripts/bench_overlay.py --library /tmp/synth10k --pairs 60    # payload, phrase starts
node tests/ui/overlay_perf.cjs http://localhost:8000 4                # drag frames, space-to-sound
```

Phase 4 (2026-11-20, the same VM; 10,000 synthetic tracks, the candidates
table padded to 481,000 rows; the browser numbers on a 300-track library with
full-length silent 44.1 kHz FLAC stems written at the stem paths):

| | Measured |
|---|---|
| Overlay payload, 200 planted pairs at 10,000 tracks | uncached p50 76 ms / p95 98 ms (max 153); cached p50 7.1 / p95 8.7 ms |
| Payload size, placements priced | 83 KB (11 KB gzipped), 13 landings (median) |
| Planted drop-ins: incoming phrase starts within one 46 ms frame of the original's | 581 of 581 |
| Canvas draw while dragging (152 draws, 2 runs) | p95 0.3–0.4 ms, max 0.6 ms; 0 of 168 frames over 25 ms |
| Space to sounding (the one player, hook clips cut on request) | 94–259 ms over 8 auditions |

Read it with: real stems are stereo and longer to cut and decode than silent
mono FLAC; the first audition of a session also starts the AudioContext.

**Import to pairs, threads and storage** (Phase 5; synthetic, no Docker
needed):

```bash
python scripts/sim_import.py --library /tmp/synth5k --imports 50 --orders 20 --out /tmp/sim_import
python scripts/timing_gate_share.py --pairs 3000            # read-only, any library
python scripts/storage_report.py --calibrate --project 10000
```

`sim_import.py` takes a scored synthetic library (`synth_library.py`, then
Score library — about 30 min at 5,000 tracks), sets aside 50 tracks' stems
and allin1 rows, and runs the real scorer on each at its three states (after
its quick tier, after its first cut, after allin1; ~25 min at 5,000). The
priorities come from the production `stem_priority`; the queues are replayed
on the library's `analysis_runs` medians (Demucs 620 ms per audio second,
allin1 300, analysis 54, structure 14, download 25; the quick tier, which the
synthetic library does not log, at the readme's 40) and the measured scoring
times, for 20 arrival orders, once in arrival order (Phase 0) and once
partner-aware.

Phase 5 (2026-11-20, the same VM; 5,000 synthetic tracks, Score library
1,822 s):

| | Measured |
|---|---|
| First Drop-in pair of a 50-track import, median of 20 orders | 124.3 s arrival order · 124.3 s partner-aware |
| The same, mean | 136.0 s · 121.9 s (−10 %); faster in 2 orders of 20, 2 s slower in one |
| Imports with any Drop-in · promoted · instrumentals held back | 39 of 50 · 40 (39 of them have one) · 10 (none has one) |
| Scoring one import at 5,000 tracks: quick tier / first cut / after allin1, median | 17.0 / 13.1 / 12.4 s |
| Core budget: most threads held at once, 105 concurrent holds of 1–4 on 4 cores | 4 (a test); a hold costs 3 µs |
| allin1 runs skipped with no usable stem; tracks with a usable stem skipped | counted on the Queue; 0 of the 32 with a usable stem in the 36-case test grid (the 4 with both under the minimum are skipped) |
| Storage at 10,000 tracks of 203 s, synthetic signal (an upper bound: noise compresses worse than music) | 1.4 TB, 136 MB a track: instrumental 44.6 MB, vocals 24.5, drums 17.7, bass 18.9, other 26.2, sidecars 1.2, the mix 3.2; `keep_analysis_stems` off frees 628 GB (46 %) |
| Timing gate on the 300-track synthetic library (its grids are clean by construction; before the closing bar line, below) | 71.4 / 71.9 / 72.1 % of pairings, 85.1 / 85.4 / 85.9 % of vocal sections at 25 / 40 / 60 ms |

The instrumentals row is from when an instrumental was queued last; it now
waits its turn like any other track (§2).

Read it with: the partner-aware order cannot beat one track's own path
through download, quick, Demucs and analysis (~124 s here), and in this
library 78 % of imports — every song, none of the instrumentals — have a
Drop-in, so the first separated song nearly always yields one already; the
order helps when the batch opens with tracks that cannot (here, the
instrumentals). It is the 30 % bar of criterion 5.1 that is missed. A real
import with fewer fits for the library, or a library where Drop-ins are
rarer, is where it should show; `sim_import.py` on a real library's
`analysis_runs` says.

**Analyses side by side** (§2; 2026-12-30, a 4-core VM, one synthetic 220 s
song under four sets of bytes, real Essentia without the tag models): quick
look, analysis and first cut of 4 songs at the default worker counts took
67.2 s on threads and 34.7 s with Essentia in processes, the children's start
included; every `features`, `sections` and `analysis_frames` value identical;
peak memory 1,981 against 2,410 MB. The tag models add to that in each child
that loads them, and more cores allow more children: neither is measured yet.

**The closing bar line** (§5.7; 2026-11-20, the same VM; a fresh 300-track
synthetic library, seed 7, unscored — `timing_gate_share.py --pairs 3000`
and the overlay over 150 section pairs, each run with and without
`closing_grid`):

| | Before | After |
|---|---|---|
| Section pairings passing the gate at 25 / 40 / 60 ms (76,941) | 71.6 / 72.2 / 72.3 % | 81.3 / 81.9 / 82.0 % |
| Vocal sections with a passing bed at 25 ms (13,350) | 84.2 % | 84.4 % |
| Worst bar-line error, median / p90 | 9.1 / 1,730 ms | 8.0 / 205 ms |
| Overlay landings dragged off the library's, shown **gated** (1,436) | 43.5 % | 20.0 % |

It changes stored scores: a pairing that was failed for its closing line now
passes and is placed, so the next Score library can store a different bed
section for a vocal section, and rows that were not stored at all. Re-run
Score library after upgrading.

**Exact tempo and bar lines** (§5.5, §5.7; 2027-01-02, a 4-core VM; two
synthetic libraries of 120 tracks with 8 planted drop-ins each, tempo and
sections rounded as the real tools round them):

| Seed 21 · seed 33 | Before | After |
|---|---|---|
| Song pairs with a pairing that passes the timing gate | 1,936 · 2,330 | 5,457 · 5,624 |
| Planted drop-ins in their vocal's top five | 2 · 2 of 8 | 8 · 8 of 8 |
| Planted drop-ins not listed at all | 5 · 6 of 8 | 0 · 0 |
| allin1 sections missing their first bar line | 48 · 47 % | 0 |
| Score library (more pairs to keep) | 15 · 17 s | 20 · 23 s |

Putting the stored bar lines back took 1.7 s for 120 tracks, once. Run Score
library after upgrading. Not measured on real records: how many of a real
library's pairs were lost depends on its tempos (two songs at the same tempo
were rounded alike and still paired).

**Equal sections** (§5.7, §7; 2026-12-30, the same VM; two 300-track
synthetic libraries, Score library before and after). Section names, the
reward for a bed that used to be sung, the charge for a bed longer than the
vocal and the gate on a short phrase over a long bed all stopped counting:

| | Before | After | Share possible |
|---|---|---|---|
| Seed 9: beds nobody sang over, in the top 500 | 1.6 % | 22.8 % | 25 % |
| Choruses among those 500 beds | 92.6 % | 40.2 % | 39 % |
| Best stored total: chorus / verse / build / breakdown / drop bed | 0.799 / 0.779 / 0.770 / 0.740 / 0.756 | 0.813 / 0.801 / 0.798 / 0.794 / 0.793 | |
| 30 planted drop-ins: in their vocal's top five · tagged Drop-in | 25 · 29 | 26 · 29 | 30 |
| Share of stored vocal rows that are Drop-ins | 6.8 % | 6.7 % | |
| Score library | 77 s, 85 s | 95 s, 109 s | |

It takes about a quarter longer: twice as many bed sections are placed per
vocal section (`TIMED_CANDIDATES` 8), since most now tie on the fit. Re-run
Score library after upgrading; until then no pair is tagged Drop-in.

**The original match** (§5.7; 2026-12-31, the same VM). No pop audio: the
songs are a synthetic library of 387 whose chords and bass, bar by
bar, are real music — 166 pairs of Bach chorales that set the **same hymn tune**
to a different accompaniment, each moved to a random key. One setting's vocal
over the other's accompaniment is a pair known to work, so its rank says
whether the scorer can hear it. "Badly cut" starts 40 % of the sections one to
seven bars off their phrase, as an automatic cut does.

| | Without it (weight 0) | With it, badly cut | With it, cut cleanly |
|---|---|---|---|
| The proven partner's median rank for its vocal | 109 | 39 | 29 |
| In the vocal's top five · top ten | 5 % · 8 % | 27 % · 31 % | 32 % · 37 % |
| Transposed to the right key | 36 % | 91 % | 89 % |
| Landing on the right bar | — | 90 % | — |

The prototype's target (median 27, 39 % in the top ten, 91 % right key) is
narrowly missed. On two plain 300-track synthetic libraries with a bar table per
song (no real music, so only the balance and the cost are of interest):

| | Without it | With it | Share possible |
|---|---|---|---|
| Beds nobody sang over, in the top 500 | 22.8 % · 1.6 % | 41.0 % · 30.4 % | 25 % |
| Choruses among those 500 beds | 40 % · 66 % | 31 % · 39 % | 39 % |
| Score library | 112 s · 91 s | 149 s · 127 s | |

The second library plants ten drop-ins, each on a sung chorus with its bands
cleared for the vocal, so those choruses crowd its top without the comparison.
Score library takes 1.3 to 1.4 times as long, and up to twice as long where
the row cap prunes it (130 tracks, 800 rows: 7.6 s to 15.0 s; 13.6 s to 24.2 s
with each track's reserve). The first run after upgrading also averages each
song's stored frames into its bars, once (about 7 ms and 5 KB a song). Re-run
Score library after upgrading.

## 9. Open work

1. **Measure a fresh library end to end** — `scripts/bench_one_pass.py` over
   ~30 tracks in Docker: the per-stage medians, the sidecar storage per track,
   and proof that every stage ran once per track:
   `docker compose exec app python scripts/bench_one_pass.py /data/incoming`,
   then `docker compose exec app python scripts/storage_report.py --project 10000`
   for the real disk per track (the §8 storage line is a synthetic signal).
   The stage medians it leaves in `analysis_runs` are what
   `scripts/sim_import.py` replays — re-run it on them (§8). Nothing has run the one-pass
   pipeline from download on real audio yet (Demucs 4-stem, Essentia, allin1
   all in one go). The 2026-11-06 runtime pass (fold default, trimmed stem
   analysis, pairs first) was measured on synthetic audio only.
2. **Check the allin1 fold against the ensemble** — run
   `scripts/bench_allin1_models.py`. `harmonix-fold0` became the default on
   2026-11-06 for ~⅛ of the inference cost, *without* the benchmark: no fold has
   been loaded on real audio yet. If it fails the bar (off-phase 0, within-25 ms
   ≥ 0.95, boundary F ≥ 0.9, labels ≥ 0.9), set `allin1_model = harmonix-all`:
   `docker compose exec app python scripts/bench_allin1_models.py --auto 10`.
   Then measure `allin1_parallel` (half the cores each) and `demucs_overlap =
   0.1` (with an A/B listen) on the same machine.
3. **Timing gate tolerance** — report the share of pairs passing at 25 / 40 /
   60 ms on real records before settling `timing_tol_ms`; 25 ms may be tight for
   live-drummed material:
   `docker compose exec app python scripts/timing_gate_share.py --pairs 3000`.
   Check vocal phrase starts against ≥ 10 hand-marked tracks (target 90 %
   within a beat, pickups within 50 ms): mark them in a CSV
   (`song_id,onset_sec,pickup_ms`) and add `--marks /data/marks.csv`. **Run Score
   library once after upgrading first**: until 2027-01-02 a rounded tempo and
   rounded bar lines were charged to the gate (§8, *Exact tempo and bar
   lines*), and loosening the tolerance against those pairs would be fitting
   the gate to a bug. No re-analysis is needed for it.
4. **Judge pairs.** The first model trains at 10 verdicts (3+ each side) and
   earns about half of each score at 40 (`learn_k`); the term
   report needs 10 loved and 10 rejected. Nothing about
   the loop has met a real listener yet: the numbers in §8 are a synthetic one.
5. **The section weights are still set by hand.** The model re-orders the
   pairs the rules kept; it does not change which bed section a vocal section
   is paired with. Fit those weights to the verdicts once there are enough,
   with a before/after on held-out ones.
6. **allin1 features that do not reach the ear yet**: the per-bar
   `allin1_embeddings` (no reader yet). The downbeat confidence is an effort
   term (§5.7) at 0.05 — re-weigh it once there are verdicts on allin1-cut
   tracks.
7. **Engine:** the best 8/16-bar **phrase window** of each kept pairing is
   played everywhere (§5.7), but scored at weight 0, after the pairing has
   won. Still open: windows that compete for the
   rank, 32 bars, stem quality as a section term. The original match (§5.7) has
   met arranged hymns and synthetic songs, not pop records: its weight and its
   landing margins are set by hand.
8. **Check the EffNet dedup threshold on real records** (§5.6): run
   `docker compose exec app python scripts/dedup_report.py` and listen to the
   same-title pairs nearest 0.95 before moving `AUDIO_CONFIRM_MIN`.
9. **Check suspect attributes before they feed the matcher**: `dissonance` is
   near-constant, `tonal` says nearly every track is atonal, tuning medians at
   434 Hz.
10. **Studio:** a native `.flp` export (PyFLP needs a
    template saved from the user's FL version).
11. **Compute, not yet done:** confirm on the Docker image that EffNet's
    TensorFlow honours `TF_NUM_INTRAOP_THREADS` (set before its first session,
    §2; the models could not be loaded in the build sandbox — watch `top`
    during an analysis beside a separation: the process should stay at the
    core count); a CUDA Docker image
    (Demucs and allin1 already follow `allin1_device = cuda`; natten needs a
    CUDA build); phrases read from the vocal sidecar's RMS instead of a decode
    (the sidecar's 46 ms grid halves pickup precision, so it waits for a
    finer row).
12. **Foundations as they hurt:** server-side Studio projects (snapshots are
    per-browser `localStorage`), multi-resolution waveform peaks, job
    persistence across restarts, automatic lyrics for section lines.
13. **Scale, what is left** (synthetic libraries, §8). Score library
    finishes at 10,000 tracks, with or without a learned model (§5.8), but: a
    full run's **peak memory** is a few GB at
    10,000 tracks (every section in memory, plus one float32 ceiling per
    vocal × bed song pair); a **per-track** score is never pruned — a track's
    rows are all written at import, and only the next Score library trims
    them to the cap and the reserve. **`GET /api/tracks`** is kept and
    gzipped now, but a rebuild after any write still costs ~3.7 s at 10,000
    tracks (pair events commit too, so a busy session rebuilds often), and
    **a part's first match** still builds a snapshot of every section.
14. **Learning, what is left** (§5.8): the model only re-orders the rows the
    rule kept (a pair the rule's cap dropped cannot be lifted); exploration
    has no measure yet of how much it teaches. A corrected Studio rating
    reopens as rated (§5.14), but the dock still lists and plays that pair at
    the app's own transpose and bar.
15. **Planted drop-ins, after the generator gave them their edge.** A planted
    bed's instrumental now sits at its vocal's loudness for its kind, with its
    bands clear of the vocal's (`synth_library._plant_match`), so it is the
    vocal's distinctive best partner rather than one of hundreds of equal
    Drop-ins. At 2,000 tracks, after a full Score library, on each vocal's
    scoped list of vocal pairs: 35 of 40 in the top five (median rank 1;
    before: 8 of 40), 36 of 40 tagged Drop-in, 3 not listed at all. Phase 1's
    bar (90 % / 95 %) is still just missed; the three unlisted pairs are the
    place to look. (A scoped dock now lists every vocal pair before the
    instrumental-over-instrumental rows of the same songs, §3.) Re-measure
    after the closing-bar-line change (§5.7), which let more pairings through
    the timing gate.

16. **Phase 3 leftovers.** Scrolling 10,000 rows drops one frame in 181
    (33 ms).
17. **Phase 5, what is left.** Criterion 5.1 (the first Drop-in of an import
    ≥ 30 % sooner) is not met on the synthetic library (§8: mean −10 %,
    median 0): the first separated song nearly always has a Drop-in there.
    Measure on a real library (`sim_import.py --library` a copy, after
    `bench_one_pass.py` has filled `analysis_runs`) before tuning the bands
    (`stem_promise_many` / `stem_promise_some`) — at 5,000 tracks nearly every
    song lands in the top band, so within a batch the bands rarely
    discriminate. The storage numbers are a synthetic signal: run
    `storage_report.py` on real stems. Score library itself holds one core of
    the budget; the learning retrain (sklearn's OpenMP pool) is not in the
    budget — it only runs while the pipeline is idle (§5.8).

Not worth doing: raising the `rhythm` or `structure` section weights (`rhythm`
saturates on 4/4 dance music; `structure` reads section names, §7); keeping
the torch Demucs loaded (its load is 2–5 s of a run; on a Mac the kept engines
do it, §5.3); a measured BPM column
in Discover (nothing outside the library is analysed).
