import { useEffect, useRef } from "react";
import { ScreenHeader } from "../shell/ScreenHeader";
import { track } from "../events";
import { HAND } from "../hooks/useMatchFinder";
import { PairCard } from "./PairCard";
import { keyOf, pairKey } from "./pairs/pairModel";

// Find a match: say what you want to make (a genre, a tempo, an energy) and
// get a handful of mashups to try, instead of working down the pair dock.
// The cards are the dock's own. Everything about WHICH pairs is the server's
// (GET /api/mashups/suggest); hooks/useMatchFinder.js holds the state.

const ENERGIES = [["", "Any"], ["low", "Chill"], ["mid", "Groovy"], ["high", "Peak time"]];
const TOP_GENRES = 8;
// The heading over close suggestions: what they keep of the brief and the one
// thing they miss (the row's `near`).
const nearTitle = (near, b) => {
  if (near === "tempo") return "A little off your tempo";
  const kept = [near !== "genre" && b.genre && "genre", b.bpm != null && "tempo",
    near !== "energy" && b.energy && "energy"].filter(Boolean).join(" and ");
  return `Right ${kept}, different ${near}`;
};

export function MatchFinder({ finder, ratings, notes, player, durationOf, onOpenStudio,
                              onOpenLibrary, keysOn = true }) {
  const { options, brief, setBrief, ask, asked, rows, visible, loading, error,
          cursor, setCursor, expanded, setExpanded, left, more, hide } = finder;
  const listRef = useRef(null);

  const play = (c, at) => player.toggle({
    kind: "pair", key: keyOf(c), candidate: c, title: c.vocal_title,
    subtitle: `over ${c.inst_title}`, context: "match", rank: at + 1,
  });
  const studio = (c) => {
    player.stop();
    track("open_studio", c, { context: "match" });
    onOpenStudio(c);
  };
  const toggle = (c, at) => {
    setCursor(at);
    const k = pairKey(c);
    if (expanded !== k) track("expand", c, { context: "match", rank: at + 1 });
    setExpanded(expanded === k ? null : k);
  };

  // Keys: arrows move, space loop, 1–5 rate, ⏎ expand, O Studio, h hide.
  useEffect(() => {
    if (!keysOn) return undefined;
    const onKey = (e) => {
      const el = e.target;
      if (el && (["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName) || el.isContentEditable)) return;
      if (e.metaKey || e.ctrlKey || e.altKey || e.defaultPrevented) return;
      // A focused button keeps its own ⏎ and space.
      if (el?.tagName === "BUTTON" && (e.key === "Enter" || e.key === " ")) return;
      const c = visible[cursor];
      if (!c) return;
      // Two cards to a row on a wide screen, so ←→ read as naturally as ↑↓.
      if (e.key === "ArrowDown" || e.key === "ArrowRight") setCursor(Math.min(visible.length - 1, cursor + 1));
      else if (e.key === "ArrowUp" || e.key === "ArrowLeft") setCursor(Math.max(0, cursor - 1));
      else if (e.key === " ") play(c, cursor);
      else if (e.key === "Enter") toggle(c, cursor);
      else if (/^[1-5]$/.test(e.key)) ratings.rate(c, Number(e.key), "match");
      else if (e.key === "o" || e.key === "O") studio(c);
      else if (e.key === "h" || e.key === "H") hide(c);
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  useEffect(() => {
    listRef.current?.querySelector(".pair-card.focused")?.scrollIntoView({ block: "nearest" });
  }, [cursor]);

  const genres = options?.genres || [];
  const top = genres.slice(0, TOP_GENRES);
  const rest = genres.slice(TOP_GENRES);
  const lo = Math.floor(options?.bpm_min ?? 70), hi = Math.ceil(options?.bpm_max ?? 180);
  const startBpm = Math.min(hi, Math.max(lo, 126));
  const noPairs = options && options.pairs === 0;

  const cards = [];
  let section = null;                                  // the last row's `near`
  visible.forEach((c, i) => {
    if (c.near && c.near !== section) {
      cards.push(<h2 key={`near-${c.near}`} className="mf-near">{nearTitle(c.near, brief)}</h2>);
    }
    section = c.near;
    cards.push(
      <PairCard key={pairKey(c)} candidate={c}
        rating={ratings.ratingOf(c)}
        onRate={(n) => { setCursor(i); ratings.rate(c, n, "match"); }}
        reasons={ratings.reasonsOf(c)} onReason={(r) => ratings.toggleReason(c, r)}
        focused={i === cursor} expanded={expanded === pairKey(c)}
        playing={player.kind === "pair" && player.source.key === keyOf(c) && player.pair.playing}
        onSelect={() => setCursor(i)} onToggle={() => toggle(c, i)}
        onPlay={() => { setCursor(i); play(c, i); }}
        onStudio={() => { setCursor(i); studio(c); }}
        onHide={() => hide(c)}
        note={notes.noteOf(c)} onNote={(n) => notes.save(c, n)}
        durationOf={durationOf} />,
    );
  });

  return (
    <main className="mf">
      <ScreenHeader title="Find a match" sub="mashups to try, from songs in your library" />
      <div className="mf-scroll">
        <form className="mf-brief" onSubmit={(e) => { e.preventDefault(); ask(); }}>
          <fieldset>
            <legend>Genre</legend>
            <div className="mf-row">
              <Pick on={!brief.genre} onClick={() => setBrief({ genre: "" })}>Any</Pick>
              {top.map((g) => (
                <Pick key={g.genre} on={brief.genre === g.genre}
                  title={`${g.songs} songs with pairs`}
                  onClick={() => setBrief({ genre: g.genre })}>{g.genre}</Pick>
              ))}
              {rest.length > 0 && (
                <select className={rest.some((g) => g.genre === brief.genre) ? "on" : ""}
                  aria-label="More genres"
                  value={rest.some((g) => g.genre === brief.genre) ? brief.genre : ""}
                  onChange={(e) => setBrief({ genre: e.target.value })}>
                  <option value="">More genres…</option>
                  {rest.map((g) => <option key={g.genre} value={g.genre}>{g.genre} ({g.songs})</option>)}
                </select>
              )}
            </div>
          </fieldset>
          <fieldset>
            <legend>Tempo</legend>
            <div className="mf-row">
              <Pick on={brief.bpm == null} onClick={() => setBrief({ bpm: null })}>Any</Pick>
              <input type="range" min={lo} max={hi} step="1" aria-label="Tempo in BPM"
                className={brief.bpm == null ? "off" : ""}
                value={brief.bpm ?? startBpm}
                onChange={(e) => setBrief({ bpm: Number(e.target.value) })} />
              <span className="mf-bpm mono">{brief.bpm == null ? "any BPM" : `${brief.bpm} BPM ± 5`}</span>
            </div>
          </fieldset>
          <fieldset>
            <legend>Energy</legend>
            <div className="mf-row">
              {ENERGIES.map(([id, label]) => (
                <Pick key={id} on={brief.energy === id} onClick={() => setBrief({ energy: id })}>{label}</Pick>
              ))}
            </div>
          </fieldset>
          {!asked && (
            <button type="submit" className="btn-primary mf-go" disabled={!options || noPairs}>
              Suggest mashups
            </button>
          )}
        </form>

        {error && <div className="error-text mf-msg" role="alert">Could not load suggestions: {error}</div>}
        {noPairs && (
          <div className="mf-msg">
            <b>No pairs to suggest yet.</b>
            <span>Import a few songs and let them finish processing, then come back.</span>
            <button className="ui-btn" onClick={onOpenLibrary}>Go to the Library</button>
          </div>
        )}
        {asked && !loading && !error && !noPairs && rows.length === 0 && (
          <div className="mf-msg">
            <b>Nothing new fits that.</b>
            <span>You may have rated every match already. Set one of the three to Any, or import
              more songs like it from Discover.</span>
          </div>
        )}

        <div className={`mf-list${loading ? " loading" : ""}`} ref={listRef} aria-busy={loading}>
          {rows.length > 0 && rows[0].near && (
            <p className="mf-none">Nothing new fits all of that, but these are close.</p>
          )}
          {cards}
        </div>
        {left > 0 && (
          <button className="ui-btn mf-more" onClick={more}>Show {Math.min(HAND, left)} more</button>
        )}
      </div>
      {visible.length > 0 && (
        <div className="pd-keys"><span className="mono">
          arrows move · space loop · 1–5 rate · ⏎ expand · h hide · O or double-click Studio</span></div>
      )}
    </main>
  );
}

function Pick({ on, onClick, title, children }) {
  return (
    <button type="button" className={`mf-pick${on ? " on" : ""}`} aria-pressed={on}
      title={title} onClick={onClick}>{children}</button>
  );
}
