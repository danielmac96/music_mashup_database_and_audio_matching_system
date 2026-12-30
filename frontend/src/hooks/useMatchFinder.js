import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import { track } from "../events";
import { toast } from "../toast";
import { pairKey } from "../components/pairs/pairModel";

// Find a match: a brief (genre, tempo, energy, each optional) and the mashups
// the server suggests for it (GET /api/mashups/suggest). The first list waits
// for the button; after that a change to the brief asks again on its own.

const BRIEF_KEY = "mashup.matchBrief.v1";
export const HAND = 6;                       // suggestions dealt at a time
export const EMPTY_BRIEF = { genre: "", bpm: null, energy: "" };

const savedBrief = () => {
  try { return { ...EMPTY_BRIEF, ...JSON.parse(localStorage.getItem(BRIEF_KEY) || "{}") }; }
  catch { return EMPTY_BRIEF; }
};

export function useMatchFinder({ active, player }) {
  const [options, setOptions] = useState(null);
  const [brief, setBriefState] = useState(savedBrief);
  const [asked, setAsked] = useState(false);
  const [rows, setRows] = useState([]);
  const [shown, setShown] = useState(HAND);
  const [cursor, setCursor] = useState(0);
  const [expanded, setExpanded] = useState(null);      // a pairKey, or null
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const request = useRef(0);

  // What the library can be asked for moves with every import and re-score, so
  // it is read each time the page opens.
  useEffect(() => {
    if (!active) return undefined;
    let live = true;
    api.getSuggestOptions().then((o) => { if (live) { setOptions(o); setError(null); } })
      .catch((e) => { if (live) setError(e.message); });
    return () => { live = false; };
  }, [active]);

  const suggest = useCallback(async (b) => {
    const mine = ++request.current;
    setAsked(true); setLoading(true); setError(null);
    try {
      const d = await api.getSuggestions(b);
      if (mine !== request.current) return;            // a newer brief is out
      setRows(d.candidates || []);
      setShown(HAND); setCursor(0); setExpanded(null);
    } catch (e) {
      if (mine === request.current) { setRows([]); setError(e.message); }
    } finally {
      if (mine === request.current) setLoading(false);
    }
  }, []);

  const timer = useRef(null);
  useEffect(() => () => clearTimeout(timer.current), []);
  const setBrief = useCallback((patch) => {
    const next = { ...brief, ...patch };
    setBriefState(next);
    try { localStorage.setItem(BRIEF_KEY, JSON.stringify(next)); } catch { /* this visit only */ }
    clearTimeout(timer.current);
    if (asked) timer.current = setTimeout(() => suggest(next), 250);
  }, [brief, asked, suggest]);
  const ask = useCallback(() => { clearTimeout(timer.current); suggest(brief); }, [brief, suggest]);

  const visible = rows.slice(0, shown);
  // `shown` events, once per list, as each hand is dealt.
  const logged = useRef({ rows: null, n: 0 });
  useEffect(() => {
    if (!active) return;
    if (logged.current.rows !== rows) logged.current = { rows, n: 0 };
    rows.slice(logged.current.n, shown).forEach((c, i) =>
      track("shown", c, { context: "match", rank: logged.current.n + i + 1 }));
    logged.current.n = Math.max(logged.current.n, Math.min(shown, rows.length));
  }, [active, rows, shown]);

  // The next cards' clips decode ahead, as in the dock.
  const { prefetch } = player.pair;
  useEffect(() => {
    if (active && rows.length) prefetch(rows.slice(cursor, Math.min(cursor + 3, shown)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, rows, cursor, shown]);

  // Hiding is a display preference, never a verdict; Undo puts the card back.
  const hide = useCallback(async (c) => {
    const at = rows.indexOf(c);
    if (at < 0) return;
    const drop = () => setRows((rs) => rs.filter((r) => pairKey(r) !== pairKey(c)));
    const back = () => setRows((rs) => (rs.some((r) => pairKey(r) === pairKey(c)) ? rs
      : [...rs.slice(0, at), c, ...rs.slice(at)]));
    drop();
    track("hide", c, { context: "match" });
    try {
      await api.hidePair(c.vocal_song_id, c.inst_song_id);
      toast(`Hidden: ${c.vocal_title} over ${c.inst_title}`, { label: "Undo", onClick: async () => {
        back();
        try { await api.unhidePair(c.vocal_song_id, c.inst_song_id); }
        catch (e) { drop(); toast(`Could not bring that pair back: ${e.message}`); }
      } });
    } catch (e) {
      back();
      toast(`Could not hide that pair: ${e.message}`);
    }
  }, [rows]);

  // Studio's "Next pair": the suggestion after this one, dealing another hand
  // when the shown ones run out. Null at the end of the list.
  const next = () => {
    const at = cursor + 1;
    if (at >= rows.length) return null;
    if (at >= shown) setShown((n) => n + HAND);
    setCursor(at);
    return rows[at];
  };

  return { options, brief, setBrief, ask, asked, rows, visible, loading, error, hide,
           cursor: Math.min(cursor, Math.max(0, visible.length - 1)), setCursor,
           expanded, setExpanded, next,
           left: Math.max(0, rows.length - shown),
           more: () => { setCursor(shown); setShown((n) => n + HAND); } };
}
