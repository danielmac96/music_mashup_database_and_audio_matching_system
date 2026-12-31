import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { toast } from "../toast";
import { keyOf, pairKey, REASON_KEYS, reasonsFor } from "../components/pairs/pairModel";
import { TIERS } from "../theme";
import { track, trackEach, trackShown } from "../events";
import { vocalPairsFirst } from "../why";
import { parseQuery } from "./useLibraryFilters";

// The pair dock: what it shows, where the cursor is, and what the keyboard does.
//
// The dock is the reason the tabs became a rail. Judging a pair is the
// expensive part of this app, and it used to cost a tab switch plus finding
// your place again. Here the list is always beside the library, and a whole
// judgement is one keypress.
//
// The filters, the order and the search go to GET /api/mashups, so they rank
// and narrow the whole library, not the page; changing one refetches. Only the
// tier chips and a tempo range typed in the search ("124-128") narrow the rows
// already fetched.
const AUTO_ADVANCE_KEY = "mashup.dockAutoAdvance.v1";

// The two orders on offer, both the server's.
export const ORDERS = [
  ["score", "Easy first",
   "By tier, Drop-ins first inside each, then best fit minus effort."],
  ["dropin", "Drop-ins first", "Every Drop-in pair first, best fit first."],
];

const LIMIT = 40;
// One song may not own the dock. Three rows is enough to show that a pair works
// at more than one moment without a single strong vocal taking the page.
const MAX_PER_SONG = 3;

// The filters. Every one of them runs in SQL (get_candidates_enriched):
// narrowing a page the server already truncated would search the top 40, not
// the library. The route answers more than these; the dock offers the ones
// that say what to build.
export const DOCK_FILTERS = {
  search: "", maxEffort: null, genre: "", energy: "", bpmBand: "",
  // Keepers ("rated" / "loved") and the opposite ("unrated"); the key the pair
  // LANDS in (the vocal's) within keyTol Camelot steps.
  rated: "", key: "", keyTol: 1,
  // Only Drop-in pairs — the server's rule (matcher/compat.dropin).
  dropin: false,
};

// The dock's search box in the Library's language (3B, useLibraryFilters.
// parseQuery): pair words become real filters on ⏎ — Drop-ins, tiers, effort,
// rated, the key the pair lands in (8A, or 8A~ for ±1) and the vocal's BPM
// range — and only the leftover text is searched by title and artist.
const EFFORT_MAX = { free: 0.25, light: 0.5 };
export function pairQuery(q) {
  const { parsed, rest } = parseQuery(q, []);
  const patch = {};
  const read = [];
  if (parsed.dropin) { patch.dropin = true; read.push("Drop-ins only"); }
  if (parsed.rated) { patch.rated = parsed.rated; read.push(parsed.rated); }
  if (parsed.effort) {
    if (EFFORT_MAX[parsed.effort]) {
      patch.maxEffort = EFFORT_MAX[parsed.effort];
      read.push(parsed.effort === "free" ? "free builds" : "free or light builds");
    } else read.push("heavy: no filter for it");
  }
  if (parsed.keys?.length) {
    patch.key = parsed.keyNeighbours?.[0] || parsed.keys[0];
    patch.keyTol = parsed.keyNeighbours ? 1 : 0;
    read.push(`lands in ${patch.key}${patch.keyTol ? " ±1" : ""}`);
  }
  if (parsed.tiers) read.push(parsed.tiers.join(", "));
  if (parsed.bpm) read.push(`vocal ${parsed.bpm[0]}–${parsed.bpm[1]} BPM`);
  if (parsed.qualityMin != null) read.push("stem quality applies to parts");
  return { patch, tiers: parsed.tiers || [], bpm: parsed.bpm || null, rest, read };
}

// How many filters differ from the defaults (search is shown on its own).
export function activeFilterCount(f) {
  return Object.keys(DOCK_FILTERS)
    .filter((k) => k !== "search" && k !== "keyTol" && f[k] !== DOCK_FILTERS[k]).length;
}
// The list route's query options for a filter set — shared by the fetch and
// "load more", so page two is the same query as page one.
function filterOpts(f) {
  return {
    search: f.search.trim(), maxEffort: f.maxEffort, genre: f.genre,
    energy: f.energy, bpmBand: f.bpmBand,
    rated: f.rated, key: f.key, keyTol: f.keyTol, dropin: f.dropin,
  };
}

// The fetched rows on show: hidden pairs out, and a typed tempo range (on the
// vocal, which the bed is conformed to) applied. `hiddenKeys` holds song-pair
// keys (pairKey): hiding is per song pair, and a card may be showing any of its
// section pairings when it is hidden.
export function applyLoadedFilters(rows, vocalBpm, hiddenKeys) {
  return rows.filter((c) => !hiddenKeys.has(pairKey(c))
    && (!vocalBpm || (c.vocal_bpm != null
      && c.vocal_bpm >= vocalBpm[0] && c.vocal_bpm <= vocalBpm[1])));
}

const TIER_INDEX = Object.fromEntries(TIERS.map((t, i) => [t.id, i]));

// `player` is the app-wide one from usePlayer. The dock borrows it, so the bar
// at the bottom is showing the same pair the dock's cursor is on.
export function usePairDock({ selectedTrackId, role = "vocal", ratings,
                              onOpenStudio, player }) {
  const [order, setOrder] = useState("score");
  const [rows, setRows] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [cursor, setCursor] = useState(0);
  const [expanded, setExpanded] = useState(null);       // a pairKey, or null
  // Section pairings per card. The list shows one row per song pair; a card
  // steps through every stored pairing of those two songs (‹ ● ○ ○ ›).
  // `options` is the fetched pairings (best score first) per pairKey,
  // `optIdx` the one on screen. Both are reset whenever the list refetches.
  const [options, setOptions] = useState({});
  const [optIdx, setOptIdx] = useState({});
  // A pair whose pairings failed to load is not retried on every render (the
  // focus effect would toast forever); a refetch of the list clears it.
  const failedOpts = useRef(new Set());
  const [filters, setFiltersState] = useState(DOCK_FILTERS);
  const [vocalBpm, setVocalBpmState] = useState(null);   // [lo, hi], typed in the search
  const [tierOn, setTierOn] = useState([]);
  const [hasMore, setHasMore] = useState(false);
  // Pairs hidden this session stay loaded, so Undo can put them back; the
  // server already leaves them out.
  const [hiddenKeys, setHiddenKeys] = useState(() => new Set());
  // Re-fetch the same list — after something it shows changed elsewhere (a
  // section line typed on Track detail).
  const [nonce, setNonce] = useState(0);
  const reload = useCallback(() => setNonce((n) => n + 1), []);
  const [loadingMore, setLoadingMore] = useState(false);
  const setFilters = useCallback(
    (patch) => setFiltersState((f) => ({ ...f, ...patch })), []);
  const resetFilters = useCallback(() => setFiltersState(DOCK_FILTERS), []);
  const setVocalBpm = useCallback((r) => { setVocalBpmState(r); setCursor(0); }, []);
  const resetLoaded = useCallback(() => { setVocalBpmState(null); setTierOn([]); }, []);
  const toggleTier = useCallback((id) => {
    setTierOn((t) => (t.includes(id) ? t.filter((x) => x !== id) : [...t, id]));
    setCursor(0);
  }, []);
  // Which pair the transport is actually on, keyed by the pair's four ids. It
  // is DERIVED from the player rather than tracked here: a local copy would go
  // stale the moment anything else took the audio away.
  const armedKey = player.kind === "pair" ? player.source.key : null;
  const audio = player.pair;

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    const opts = { limit: LIMIT, maxPerSong: MAX_PER_SONG, ...filterOpts(filters) };
    if (selectedTrackId != null) {
      // Scoping by role, because a track can be either side of a pair.
      if (role === "instrumental") opts.instSongId = selectedTrackId;
      else opts.vocalSongId = selectedTrackId;
    }
    opts.order = order;
    api.getMashups(opts)
      .then((d) => {
        if (cancelled) return;
        const got = d.candidates || [];
        setRows(got);
        // The weights these totals were ranked with, for each card's Why bar.
        if (d.tune) setTuneBase(d.tune);
        // Implicit signal: the top of this fetch was put in front of the user.
        trackShown(got, "dock");
        setHasMore(got.filter((r) => !r.explore).length >= LIMIT);
        setCursor(0);
        setExpanded(null);
        setOptions({});
        setOptIdx({});
        failedOpts.current.clear();
      })
      .catch((e) => { if (!cancelled) setError(e.message); })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [selectedTrackId, role, order, filters, nonce]);

  const rowsRef = useRef(rows);
  rowsRef.current = rows;

  // The next page of the same server-side list. The offset is applied after
  // the per-song cap, so page two continues exactly where page one stopped.
  const loadMore = useCallback(async () => {
    if (loadingMore) return;
    setLoadingMore(true);
    // An exploration row (row.explore, readme §5.8) is inserted beside the
    // ranked rows, never in place of one: the offset counts only the ranked.
    const opts = { limit: LIMIT, maxPerSong: MAX_PER_SONG, ...filterOpts(filters),
                   offset: rowsRef.current.filter((r) => !r.explore).length };
    if (selectedTrackId != null) {
      if (role === "instrumental") opts.instSongId = selectedTrackId;
      else opts.vocalSongId = selectedTrackId;
    }
    opts.order = order;
    try {
      const d = await api.getMashups(opts);
      const got = d.candidates || [];
      setRows((rs) => {
        const seen = new Set(rs.map(keyOf));
        return [...rs, ...got.filter((r) => !seen.has(keyOf(r)))];
      });
      setHasMore(got.filter((r) => !r.explore).length >= LIMIT);
    } catch (e) {
      toast(`Could not load more pairs: ${e.message}`);
    } finally {
      setLoadingMore(false);
    }
  }, [loadingMore, filters, selectedTrackId, role, order]);

  // Rows after the loaded narrowing, with tier counts taken BEFORE the tier
  // chips narrow them (a chip says how many it would show).
  const { filtered, tierCounts } = useMemo(() => {
    const out = applyLoadedFilters(rows, vocalBpm, hiddenKeys);
    const counts = Object.fromEntries(TIERS.map((t) => [t.id, 0]));
    out.forEach((c) => { if (c.confidence_tier in counts) counts[c.confidence_tier] += 1; });
    return { filtered: out, tierCounts: counts };
  }, [rows, vocalBpm, hiddenKeys]);

  // Under Easy first the cards are grouped under tier headers: the tier
  // is the API's confidence_tier, so a measured close-call can sit a tier below
  // its percentile — grouping keeps the order inside each tier.
  // The weights the rows were ranked with (the listing's `tune`): the Why bar.
  const [tuneBase, setTuneBase] = useState(null);
  const grouped = order === "score";
  const visible = useMemo(() => {
    let out = tierOn.length ? filtered.filter((c) => tierOn.includes(c.confidence_tier)) : filtered;
    if (grouped) {
      out = out.map((c, i) => [c, i]).sort((a, b) =>
        (TIER_INDEX[a[0].confidence_tier] ?? 9) - (TIER_INDEX[b[0].confidence_tier] ?? 9) || a[1] - b[1])
        .map(([c]) => c);
    }
    // Scoped, vocal pairs lead whatever the tier grouping did.
    if (selectedTrackId != null) out = vocalPairsFirst(out);
    return out;
  }, [filtered, tierOn, grouped, selectedTrackId]);

  // What the cards SHOW: each listed row swapped for the section pairing its
  // stepper is on. Filters, tier chips and grouping above run on the listed
  // rows, so stepping never moves a card; everything below — the keys, ▶,
  // stars, hide, Studio — acts on the pairing on screen.
  const display = useMemo(() => visible.map((c) => {
    const k = pairKey(c);
    const i = optIdx[k];
    return i != null && options[k]?.[i] ? options[k][i] : c;
  }), [visible, options, optIdx]);

  const listedTier = useMemo(
    () => new Map(visible.map((c) => [pairKey(c), c.confidence_tier])), [visible]);

  const visibleRef = useRef(display);
  visibleRef.current = display;

  // Export the top N cards on screen as FL session folders, one zip: exactly
  // those pairs and the section pairings they show, whatever narrowed them.
  const exportBatch = useCallback((topN) => {
    const picked = visibleRef.current
      .filter((c) => (c.combo_type || "vocal_over_instrumental") === "vocal_over_instrumental")
      .slice(0, topN);
    trackEach("fl_export", picked, "dock");
    return api.startSessionBatch({ pairs: picked.map((c) => ({
      vocal_song_id: c.vocal_song_id, inst_song_id: c.inst_song_id,
      vocal_section_idx: c.vocal_section_idx ?? null,
      inst_section_idx: c.inst_section_idx ?? null,
    })) });
  }, []);
  const current = display[Math.min(cursor, display.length - 1)] || null;

  // Warm the next rows' clips so stepping down the list is instant rather than
  // a decode you can hear waiting for.
  useEffect(() => {
    if (display.length) audio.prefetch(display.slice(cursor, cursor + 3));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cursor, display]);

  // Keepers already list every judged pairing as its own card; a stepper there
  // would show the same pairing twice.
  const stepsOn = filters.rated !== "rated" && filters.rated !== "loved";
  const optionsRef = useRef(options);
  optionsRef.current = options;
  const loadingOpts = useRef(new Set());
  const loadOptions = useCallback(async (c) => {
    const k = pairKey(c);
    if (optionsRef.current[k]) return optionsRef.current[k];
    if (loadingOpts.current.has(k) || failedOpts.current.has(k)) return null;
    loadingOpts.current.add(k);
    try {
      const d = await api.getPairings(c.vocal_song_id, c.inst_song_id,
        c.combo_type || "vocal_over_instrumental");
      const got = d.candidates || [];
      if (!got.length) { failedOpts.current.add(k); return null; }
      setOptions((m) => ({ ...m, [k]: got }));
      // Start on the pairing the list showed (not always the best: Drop-ins first
      // lists a pair by its Drop-in).
      const at = got.findIndex((o) => keyOf(o) === keyOf(c));
      setOptIdx((m) => (k in m ? m : { ...m, [k]: Math.max(0, at) }));
      audio.prefetch(got);
      return got;
    } catch (e) {
      failedOpts.current.add(k);
      toast(`Could not load the other pairings: ${e.message}`);
      return null;
    } finally {
      loadingOpts.current.delete(k);
    }
  }, [audio]);

  // The focused card's pairings are fetched as soon as it is focused, so its
  // dots are exact and its ‹ › answer at once.
  useEffect(() => {
    if (stepsOn && current && current.pairing_count > 1) loadOptions(current);
  }, [current, stepsOn, loadOptions]);

  // Where a card's stepper is: { index, count } (count 1 = no stepper).
  // Before its pairings are loaded, the listed row's own rank stands in.
  const optionOf = useCallback((c) => {
    if (!stepsOn || !c) return { index: 0, count: 1 };
    const opts = options[pairKey(c)];
    if (opts) {
      const at = opts.findIndex((o) => keyOf(o) === keyOf(c));
      return { index: Math.max(0, at), count: opts.length };
    }
    const n = c.pairing_count || 1;
    return { index: Math.min(n - 1, Math.max(0, (c.pairing_rank || 1) - 1)), count: n };
  }, [options, stepsOn]);

  // `context` says which screen asked (the events' context); anything that is
  // not a string — a click event, when this is passed as a handler — is the dock.
  const play = useCallback((candidate, context = "dock") => {
    if (!candidate) return;
    const at = visibleRef.current.findIndex((c) => keyOf(c) === keyOf(candidate));
    player.toggle({
      kind: "pair",
      key: keyOf(candidate),
      candidate,
      title: candidate.vocal_title,
      subtitle: `over ${candidate.inst_title}`,
      context: typeof context === "string" ? context : "dock",
      rank: at >= 0 ? at + 1 : null,
    });
  }, [player]);

  // Step a card to another of its section pairings: by `delta`, or to index
  // `to`. If that pair is looping, the loop follows to the new pairing, so
  // ‹ › auditions each option in turn.
  const armedRef = useRef(armedKey);
  armedRef.current = armedKey;
  const stepOption = useCallback(async (c, delta, to = null) => {
    if (!c || !stepsOn || !(c.pairing_count > 1)) return;
    const opts = await loadOptions(c);
    if (!opts) return;
    const k = pairKey(c);
    const from = Math.max(0, opts.findIndex((o) => keyOf(o) === keyOf(c)));
    const next = to != null ? Math.max(0, Math.min(opts.length - 1, to))
      : Math.max(0, Math.min(opts.length - 1, from + delta));
    if (next === from) return;
    const wasLooping = armedRef.current === keyOf(c) && audio.playing;
    setOptIdx((m) => ({ ...m, [k]: next }));
    if (wasLooping) play(opts[next]);
  }, [stepsOn, loadOptions, audio, play]);

  // After a 1–5 verdict, step to the next pair and keep looping if a loop was
  // playing — judging a list is one keypress per pair. On unless switched off
  // (a per-browser choice, for when you want the WHY chips first).
  const [autoAdvance, setAutoAdvanceState] = useState(() => {
    try { return localStorage.getItem(AUTO_ADVANCE_KEY) !== "0"; } catch { return true; }
  });
  const setAutoAdvance = useCallback((on) => {
    setAutoAdvanceState(on);
    try { localStorage.setItem(AUTO_ADVANCE_KEY, on ? "1" : "0"); } catch { /* ignore */ }
  }, []);

  const move = useCallback((delta) => {
    setCursor((c) => Math.max(0, Math.min(visibleRef.current.length - 1, c + delta)));
  }, []);

  // The pair just rated, for 8 s: its card shows the WHY chips even when
  // collapsed, and q w e r t y u tag them — after auto-advance has moved the
  // cursor on, the keys still mean the pair you just judged.
  const [lastRated, setLastRated] = useState(null);   // { key, candidate, n }
  const noteRated = useCallback((candidate, n) => {
    if (candidate && n) setLastRated({ key: keyOf(candidate), candidate, n });
  }, []);
  useEffect(() => {
    if (!lastRated) return undefined;
    const t = setTimeout(() => setLastRated(null), 8000);
    return () => clearTimeout(t);
  }, [lastRated]);

  const toggleExpand = useCallback((candidate) => {
    if (!candidate) return;
    const k = pairKey(candidate);
    setExpanded((e) => (e === k ? null : k));
  }, []);
  // Implicit signal: a card was opened up (by ⏎, a click, or auto-advance
  // carrying the expansion to the next pair).
  useEffect(() => {
    if (!expanded) return;
    const at = visibleRef.current.findIndex((c) => pairKey(c) === expanded);
    if (at >= 0) track("expand", visibleRef.current[at], { context: "dock", rank: at + 1 });
  }, [expanded]);

  // Rate, then (with auto-advance) move on — the loop follows the cursor if it
  // was playing. A click on a star never advances: you are looking at the card.
  const rateAndAdvance = useCallback((candidate, n) => {
    if (!candidate) return;
    ratings.rate(candidate, n);
    noteRated(candidate, n);
    if (!autoAdvance) return;
    const list = visibleRef.current;
    const at = list.findIndex((c) => keyOf(c) === keyOf(candidate));
    if (at < 0 || at >= list.length - 1) return;
    const wasLooping = armedKey === keyOf(candidate) && audio.playing;
    setCursor(at + 1);
    if (expanded === pairKey(candidate)) setExpanded(pairKey(list[at + 1]));
    if (wasLooping) play(list[at + 1]);
  }, [ratings, autoAdvance, armedKey, audio, play, expanded, noteRated]);

  // Hiding is a display preference, not a verdict: it is suppressed by the SQL
  // and never becomes training data. The card goes at once, and the toast's
  // Undo brings it back (later: Settings, restore hidden).
  const unhide = useCallback(async (candidate) => {
    const k = pairKey(candidate);
    setHiddenKeys((s) => { const n = new Set(s); n.delete(k); return n; });
    try { await api.unhidePair(candidate.vocal_song_id, candidate.inst_song_id); } catch { /* shown again anyway */ }
  }, []);
  const hide = useCallback(async (candidate) => {
    if (!candidate) return;
    const k = pairKey(candidate);
    setHiddenKeys((s) => new Set(s).add(k));
    if (expanded === k) setExpanded(null);
    track("hide", candidate, { context: "dock" });
    try {
      await api.hidePair(candidate.vocal_song_id, candidate.inst_song_id);
      toast(`Hidden: ${candidate.vocal_title} over ${candidate.inst_title}`,
        { label: "Undo", onClick: () => unhide(candidate) });
    } catch (e) {
      setHiddenKeys((s) => { const n = new Set(s); n.delete(k); return n; });
      toast(`Could not hide that pair: ${e.message}`);
    }
  }, [expanded, unhide]);

  const openStudio = useCallback((candidate) => {
    if (!candidate) return;
    player.stop();
    track("open_studio", candidate, { context: "dock" });
    onOpenStudio(candidate);
  }, [player, onOpenStudio]);

  // The keyboard model, from the dock's own footer: ↑↓ move, space loop, 1–5
  // rate (and advance), ⏎ expand, O open in Studio, V/B solo, h hide.
  // `enabled` stops it firing while another screen is on top. The Library
  // table stops its own keys, so these act when the table is not focused.
  const bindKeys = useCallback((enabled, { space = true } = {}) => {
    if (!enabled) return undefined;
    const onKey = (e) => {
      const el = e.target;
      if (el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA"
        || el.tagName === "SELECT" || el.isContentEditable)) return;
      if (e.metaKey || e.ctrlKey || e.altKey || e.defaultPrevented) return;
      const list = visibleRef.current;
      const row = list[Math.min(cursor, list.length - 1)] || null;

      if (e.key === "ArrowDown" || e.key === "j") { e.preventDefault(); move(1); return; }
      if (e.key === "ArrowUp" || e.key === "k") { e.preventDefault(); move(-1); return; }
      // ← → step the focused card through its section pairings.
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        if (!row || !(row.pairing_count > 1)) return;
        e.preventDefault(); stepOption(row, e.key === "ArrowRight" ? 1 : -1); return;
      }
      if (e.key === " ") { if (!space) return; e.preventDefault(); play(row); return; }
      if (e.key === "Enter") { e.preventDefault(); toggleExpand(row); return; }
      if ((e.key === "o" || e.key === "O") && row) { e.preventDefault(); openStudio(row); return; }
      if (e.key === "v" || e.key === "V") {
        e.preventDefault();
        audio.setStemMode(audio.stemMode === "vox" ? "both" : "vox");
        return;
      }
      if (e.key === "b" || e.key === "B") {
        e.preventDefault();
        audio.setStemMode(audio.stemMode === "bed" ? "both" : "bed");
        return;
      }
      if (e.key === "h" || e.key === "H") { e.preventDefault(); hide(row); return; }
      if (e.key >= "1" && e.key <= "5" && row) {
        e.preventDefault();
        rateAndAdvance(row, Number(e.key));
        return;
      }
      const ri = REASON_KEYS.indexOf(e.key.toLowerCase());
      if (ri >= 0 && lastRated && ratings.toggleReason) {
        const reason = reasonsFor(lastRated.n)[ri];
        if (reason) {
          e.preventDefault();
          ratings.toggleReason(lastRated.candidate, reason.key);
          setLastRated((r) => (r ? { ...r } : r));      // keep the chips up another 8 s
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [cursor, move, play, toggleExpand, openStudio, hide, audio, rateAndAdvance,
      lastRated, ratings, stepOption]);

  return {
    // The tier header a card sits under is its LISTED row's: a stepped card
    // keeps its place even when the pairing on screen is another tier.
    groupTierOf: (c) => listedTier.get(pairKey(c)) ?? c.confidence_tier,
    order, setOrder, rows: display, loaded: rows.length, 
    loading, error,
    filters, setFilters, resetFilters, hasMore, loadMore, loadingMore,
    exportBatch,
    vocalBpm, setVocalBpm, resetLoaded, tierOn, toggleTier, tierCounts, grouped,
    cursor, setCursor, current, armedKey, expanded, setExpanded, toggleExpand,
    lastRated, noteRated,
    play, move, openStudio, hide, rateAndAdvance, bindKeys, audio,
    reload, autoAdvance, setAutoAdvance,
    optionOf, stepOption,
    tuneBase,
  };
}
