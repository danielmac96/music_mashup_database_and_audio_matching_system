import { useEffect, useMemo, useRef, useState } from "react";
import { StarRating } from "./StarRating";
import { CompatMeter, KeyChip, MiniWave } from "./ui/primitives";
import { useWaveform } from "../hooks/useWaveform";
import {
  BASS_CLASH_ADVICE, EFFORT_TONE, harmonyOf, pctOf, REASON_KEYS, reasonsFor, songTermsOf, termsOf,
  tierOf,
} from "./pairs/pairModel";
import { compatColor, fmtTime } from "../theme";
import { whyTerms } from "../why";

// One pair, as a card — variant C of the revamp: each side on its own line with
// its own genre, key and BPM in aligned columns, then a result line (match %,
// tier, where it lands, the transpose, the stretch, ▶ and the stars). Under
// 72px collapsed, so a laptop-height dock shows a screenful of pairs.
//
// Expanded (⏎ or a click), it shows what the score is about: the two sections
// with their waveforms, what building it takes (DO) and what to listen for
// (WATCH) from the pair's recipe, the fit terms, the measured harmony, the
// note, the WHY chips once rated, and the actions. Every number is the API's
// (confidence_tier, compat, recipe) — the card computes none of them.

const signed = (n, dec = 0) => `${n > 0 ? "+" : n < 0 ? "−" : "±"}${Math.abs(n).toFixed(dec)}`;
const FOLD = { half: "½×", double: "2×" };
// The relation, in the few characters the result line has. With a transpose
// the shift says it all; "transpose" itself is never printed.
const REL = { same: "same key", relative: "relative", adjacent: "±1 step", clash: "clash" };

// The meters the expanded card draws, in plain words (VOI / HARM / RHY / ENGY
// read as jargon to every persona who opened a card, 2026-10-15): real
// singing in the vocal section, the measured harmonic fit, bar-profile
// agreement and the two sections' energy match. Unmeasured is hatched, never zero.
export function metersOf(c) {
  const h = harmonyOf(c);
  return [
    ["Vocal", "How much real singing the vocal section carries", c.score_voice],
    ["Harmony", "The two sections' notes, measured at the played transpose",
      h.known ? c.score_key : null],
    ["Rhythm", "Per-bar onset profiles of the two sections", c.score_rhythm],
    ["Energy", "How close the two sections' energies are", c.score_energy_match],
    ["Slot", "How well the vocal replaces the one the bed section used to carry: "
      + "phrase starts on the same bars, the same register",
      c.score_slot],
    ["Backing", "How like the vocal's own backing this bed is, bar by bar: chords and bass, tone, energy",
      c.score_original],
  ];
}

// The waveform of one section: the stem's 360-point envelope, sliced to the
// section's span and resampled to `n` bars.
function SectionWave({ songId, stem, start, end, duration, role }) {
  const { waveform } = useWaveform(songId, stem);
  const peaks = useMemo(() => {
    if (!waveform?.length || !(duration > 0) || end == null || start == null) return [];
    const n = 40;
    return Array.from({ length: n }, (_, j) => {
      const t = start + ((j + 0.5) / n) * (end - start);
      return waveform[Math.min(waveform.length - 1, Math.floor((t / duration) * waveform.length))] || 0;
    });
  }, [waveform, start, end, duration]);
  if (!peaks.length) return <div className="pcx-wave empty" />;
  return <MiniWave peaks={peaks} role={role} height={16} />;
}

// ‹ ● ○ ○ › — the stored section pairings of these two songs, best score
// first. Stepping swaps everything the card prints (and what ▶ loops) to that
// pairing; the dots never toggle the card.
function PairingSteps({ c, index, count, onStep }) {
  const where = [c.vocal_section_label, c.inst_section_label].every(Boolean)
    ? ` — ${c.vocal_section_label} ▸ ${c.inst_section_label}` : "";
  const tip = `Pairing ${index + 1} of ${count}${where} · ← → steps through them`;
  return (
    <span className="pc-steps" title={tip} onClick={(e) => e.stopPropagation()}
      onDoubleClick={(e) => e.stopPropagation()}>
      <button className="pc-step" disabled={index <= 0} aria-label="Previous pairing"
        onClick={() => onStep(-1)}>‹</button>
      {Array.from({ length: count }, (_, j) => (
        <button key={j} className={`pc-dot${j === index ? " on" : ""}`}
          aria-label={`Pairing ${j + 1} of ${count}`} title={tip}
          onClick={() => onStep(0, j)} />
      ))}
      <button className="pc-step" disabled={index >= count - 1} aria-label="Next pairing"
        onClick={() => onStep(1)}>›</button>
    </span>
  );
}

// "Why this pair" (master plan 3B): what drove the rank, as one thin bar —
// the song-level match terms, the section fit, the vacated slot, the
// match with the vocal's original backing, the effort
// discount and the learned model's adjustment (score_total − score_rule), from
// the per-term values on the row and the weights the dock ranked with
// (why.whyTerms). It explains a rank; it never computes one.
const WHY_PARTS = [
  ["match", "match", "Song-level match terms: tempo, key / measured harmony, energy, room"],
  ["section", "section", "Section fit: length, voice, timing"],
  ["slot", "slot", "Lands like the bed's own vocal did: phrase starts and register"],
  ["original", "original", "How like the vocal's own backing this bed is, bar by bar: chords, bass, tone, energy"],
  ["learned", "learned", "Your learned model's adjustment"],
  ["effort", "effort", "The effort discount: stretch, transpose, unsure grid"],
];

function WhyBar({ c, base }) {
  const t = base ? whyTerms(c, base) : null;
  if (!t) return null;
  const pos = WHY_PARTS.filter(([k]) => k !== "effort" && t[k] > 0.0005);
  const neg = WHY_PARTS.filter(([k]) => (k === "effort" || k === "learned") && t[k] < -0.0005);
  const sum = [...pos, ...neg].reduce((a, [k]) => a + Math.abs(t[k]), 0) || 1;
  const words = WHY_PARTS.filter(([k]) => Math.abs(t[k]) > 0.0005)
    .map(([k, label]) => `${label} ${t[k] > 0 ? "+" : "−"}${Math.abs(t[k]).toFixed(2)}`).join(", ");
  return (
    <div className="pc-whybar" role="img" aria-label={`Why this pair: ${words}`}
      title={`Why this pair — ${words} = ${t.total.toFixed(3)}`}>
      {pos.map(([k, , why]) => (
        <i key={k} className={`w-${k}`} style={{ flexGrow: t[k] / sum }} title={`${why}: +${t[k].toFixed(3)}`} />
      ))}
      {neg.map(([k, , why]) => (
        <i key={k} className={`w-${k} neg`} style={{ flexGrow: Math.abs(t[k]) / sum }}
          title={`${why}: −${Math.abs(t[k]).toFixed(3)}`} />
      ))}
    </div>
  );
}

export function PairCard({ candidate: c, rating, onRate, focused = false, expanded = false,
                           playing = false, onSelect, onToggle, onPlay, onStudio,
                           onHide = null,
                           note = "", onNote = null,
                           reasons = [], onReason = null, durationOf = () => null,
                           justRated = false, optionIndex = 0,
                           optionCount = 1, onStep = null, tuneBase = null }) {
  const tier = tierOf(c);
  const ck = c.compat?.key || {};
  const cb = c.compat?.bpm || {};
  const cg = c.compat?.genre || {};
  const pct = pctOf(c);
  const shift = ck.shift_st ?? c.semitone_shift ?? 0;
  const keyTone = !ck.known ? "var(--muted)" : !shift ? "var(--ok)"
    : Math.abs(shift) <= 2 ? "var(--warn)" : "var(--fail)";
  const d = cb.delta_pct;
  const dTone = d == null ? "var(--muted)" : Math.abs(d) <= 2 ? "var(--ok)"
    : Math.abs(d) <= 5 ? "var(--warn)" : "var(--fail)";
  const vGenre = cg.vocal_style || cg.vocal || c.vocal_genre || "";
  const bGenre = cg.bed_style || cg.bed || c.inst_genre || "";
  const genreDiffers = cg.same === false;
  const fmtBpm = (v) => (v != null ? Number(v).toFixed(1) : "—");

  // A click on an expanded card collapses it only once a double-click is ruled
  // out: collapsing at once moved the card under the pointer, so the second
  // click of a double-click landed elsewhere and Studio never opened.
  const clickTimer = useRef(null);
  useEffect(() => () => clearTimeout(clickTimer.current), []);
  const onClick = (e) => {
    if (e.detail > 1) return;
    if (!expanded) { watchSecondClick(e); onToggle?.(); return; }
    clearTimeout(clickTimer.current);
    clickTimer.current = setTimeout(() => onToggle?.(), DBL_CLICK_MS);
  };
  // The first click opens the card at once, which can slide it out from under
  // the pointer (the card above closes, the list scrolls), so the second click
  // of a double-click used to land on another card or on a button. For half a
  // second, a click at the same spot still means THIS pair.
  const studioRef = useRef(onStudio);
  studioRef.current = onStudio;
  const opened = useRef(false);            // by the second click: its dblclick is spent
  const stopWatch = useRef(null);
  useEffect(() => () => stopWatch.current?.(), []);
  const watchSecondClick = ({ clientX: x, clientY: y }) => {
    stopWatch.current?.();
    opened.current = false;
    const second = (e) => {
      stopWatch.current?.();
      if (Math.hypot(e.clientX - x, e.clientY - y) > SECOND_CLICK_PX) return;
      e.preventDefault();
      e.stopPropagation();
      opened.current = true;
      studioRef.current?.();
    };
    const timer = setTimeout(() => stopWatch.current?.(), SECOND_CLICK_MS);
    window.addEventListener("click", second, true);
    stopWatch.current = () => {
      clearTimeout(timer);
      window.removeEventListener("click", second, true);
      stopWatch.current = null;
    };
  };
  const onDoubleClick = () => {
    if (opened.current) { opened.current = false; return; }
    clearTimeout(clickTimer.current); onStudio?.();
  };

  return (
    <div className={`pair-card${focused ? " focused" : ""}${expanded ? " expanded" : ""}`
        + `${playing ? " playing" : ""}`}
      title="Click to expand (⏎) · double-click (or O) opens Studio"
      onClick={onClick} onDoubleClick={onDoubleClick}>
      <div className="pc-grid">
        <span className="pc-role vox mono">VOX</span>
        <div className="pc-name"><span className="t vox">{c.vocal_title || "—"}</span>
          <span className="a">{c.vocal_artist || ""}</span></div>
        <span className="pc-genre">{vGenre}</span>
        <KeyChip camelot={ck.vocal || c.vocal_camelot} title="Vocal key (Camelot)" />
        <span className="pc-bpm mono" title="Vocal BPM">{fmtBpm(cb.vocal ?? c.vocal_bpm)}</span>

        <span className="pc-role bed mono">BED</span>
        <div className="pc-name"><span className="t bed">{c.inst_title || "—"}</span>
          <span className="a">{c.inst_artist || ""}</span></div>
        <span className={`pc-genre${genreDiffers ? " differs" : ""}`}
          title={`Vocal: ${[cg.vocal, cg.vocal_style].filter(Boolean).join(" / ") || "—"} · `
            + `Bed: ${[cg.bed, cg.bed_style].filter(Boolean).join(" / ") || "—"}`
            + (genreDiffers ? " — different genres" : "")}>{bGenre}</span>
        <KeyChip camelot={ck.bed || c.inst_camelot} title="Bed key (Camelot)" />
        <span className="pc-bpm mono" title="Bed BPM">{fmtBpm(cb.bed ?? c.inst_bpm)}</span>

        <div className="pc-result" onClick={(e) => e.stopPropagation()}>
          <span className="pc-pct mono" style={{ color: tier.color }}
            title={`Library percentile ${pct}: better than ${pct}% of every scored pair`}>{pct}%</span>
          <span className="pc-tier mono" style={{ color: tier.color }}
            title={`Confidence: ${tier.label} · ${pct}% match`}>
            <span className="glyph">{tier.glyph}</span> {tier.label}
          </span>
          <span className="pc-land mono" style={{ color: keyTone }}
            title={`Vocal ${ck.vocal || "?"} · bed ${ck.bed || "?"} → lands in ${ck.landing || "?"}`
              + `${ck.relation ? ` (${ck.relation})` : ""}${shift ? `. Bed transposed ${signed(shift)} semitones` : ""}`}>
            → <KeyChip camelot={ck.landing} />{" "}
            {shift ? `${signed(shift)} st` : (REL[ck.relation] || (ck.known ? "" : "key ?"))}
          </span>
          {d != null && (
            <span className="pc-delta mono" style={{ color: dTone }}
              title={`Vocal ${fmtBpm(cb.vocal)} BPM · bed ${fmtBpm(cb.bed)} BPM`
                + `${FOLD[cb.fold] ? ` played at ${cb.fold} time` : ""} · stretch ${signed(d, 1)}%`}>
              Δ{signed(d, 1)}%{FOLD[cb.fold] && <span className="fold"> {FOLD[cb.fold]}</span>}
            </span>
          )}
          {c.dropin && (
            <span className="pc-dropin mono"
              title={`Drop-in — ${c.dropin_reason || "drops straight into the bed's vocal slot"}`}>
              ⤓ Drop-in</span>
          )}
          {c.explore && (
            <span className="pc-explore mono"
              title={c.explore_reason || "Exploring: the rules like this pair and your model is unsure"}>
              ? Exploring</span>
          )}
          {c.scorer === "forced" && (
            <span className="pc-forced mono" title="Scored on request, outside the tempo or key gate — read the DO and WATCH rows">forced</span>
          )}
          {c.scorer === "provisional" && (
            <span className="pc-prov mono" title="Scored from the full mix before its stems exist — re-scored on its own when they land">prov</span>
          )}
          <span className="grow" />
          {optionCount > 1 && onStep && (
            <PairingSteps c={c} index={optionIndex} count={optionCount} onStep={onStep} />
          )}
          <button className={`pc-play${playing ? " on" : ""}`}
            title={playing ? "Stop the loop (space)" : "Loop this pair (space)"}
            onClick={(e) => { e.stopPropagation(); onSelect?.(); onPlay(); }}>{playing ? "❚❚" : "▶"}</button>
          <StarRating value={rating} onRate={onRate} size={11} />
        </div>
      </div>

      <WhyBar c={c} base={tuneBase} />

      {!expanded && justRated && rating && onReason && (
        <div className="pc-why" onClick={(e) => e.stopPropagation()}
          onDoubleClick={(e) => e.stopPropagation()}>
          <WhyRow rating={rating} reasons={reasons} onReason={onReason} keys />
        </div>
      )}

      {expanded && (
        <Expanded c={c} rating={rating} note={note} onNote={onNote} reasons={reasons}
          onReason={onReason} onStudio={onStudio}
          onHide={onHide} durationOf={durationOf} />
      )}
    </div>
  );
}

function Expanded({ c, rating, note, onNote, reasons, onReason, onStudio,
                    onHide, durationOf }) {
  const [draft, setDraft] = useState(note || "");
  useEffect(() => { setDraft(note || ""); }, [note]);
  const h = harmonyOf(c);
  const r = c.recipe || {};
  // Every step explains itself on hover (recipe.adjustments[].why) and says
  // how much work it is (free / light / heavy).
  const doChips = r.adjustments || [];
  const watch = r.warnings || [];
  const bars = (n) => (n ? ` · ${n} bars` : "");
  const span = (s, e) => (s != null && e != null ? `${fmtTime(s)}–${fmtTime(e)}` : "");
  const engine = c.scope_rank != null && c.scope_total
    ? `Engine #${c.scope_rank} of ${c.scope_total} in this scope`
    : `Library percentile ${pctOf(c)}`;
  const stop = (e) => e.stopPropagation();

  return (
    <div className="pcx" onClick={stop} onDoubleClick={stop}>
      <div className="pcx-secs">
        <span className="pc-role vox mono">VOX</span>
        <div className="pcx-sec">
          <div className="pcx-sechead"><b className="vox">{c.vocal_section_label || "section"}</b>
            <span className="mono muted">{span(c.vocal_section_start, c.vocal_section_end)}{bars(c.section_bars_vocal)}</span></div>
          {c.vocal_section_line && <span className="pcx-line">“{c.vocal_section_line}”</span>}
          <SectionWave songId={c.vocal_song_id} stem="vocals" role="vocal"
            start={c.vocal_section_start} end={c.vocal_section_end} duration={durationOf(c.vocal_song_id)} />
        </div>
        <span className="pc-role bed mono">BED</span>
        <div className="pcx-sec">
          <div className="pcx-sechead"><b className="bed">{c.inst_section_label || "section"}</b>
            <span className="mono muted">{span(c.inst_section_start, c.inst_section_end)}{bars(c.section_bars_bed)}</span></div>
          <SectionWave songId={c.inst_song_id} stem="instrumental" role="bed"
            start={c.inst_section_start} end={c.inst_section_end} duration={durationOf(c.inst_song_id)} />
        </div>
      </div>

      <div className="pcx-chips">
        <span className="caps">DO</span>
        {doChips.length ? doChips.map((a) => (
          <span key={a.key || a.text} className={`pcx-do ${a.level || ""}`}
            title={[a.why, a.level ? `${a.level} to build` : null].filter(Boolean).join(" · ")}>
            {a.text}
          </span>
        )) : <span className="pcx-do">nothing — drop both in</span>}
        {watch.length > 0 && <span className="caps watch-label">WATCH</span>}
        {watch.map((w) => (
          <span key={w.key || w.text} className="pcx-watch" title={w.why || w.text}>⚠ {w.text}</span>
        ))}
      </div>

      <div className="pcx-side pcx-sideline">
        {h.known ? (
          <span className="mono pcx-harm"
            style={{ color: compatColor(h.fitPct) }}
            title={"Measured harmony: the two sections' notes cross-correlated over 12 transpositions"
              + (h.sure ? "" : " — another transposition fits almost as well")}>
            ♪ Measured harmony {h.fitPct != null ? `${h.fitPct}%` : ""}
            {h.shift ? ` at bed ${h.shift > 0 ? "+" : ""}${h.shift} st` : ""}{h.sure ? "" : " ?"}
          </span>
        ) : (
          <span className="mono muted">♪ harmony not measured — key from the Camelot wheel</span>
        )}
        {h.bassClash && <span className="pcx-clash" title={BASS_CLASH_ADVICE}>✕ bass clash</span>}
        {c.effort_label && (
          <span className={`small pcx-effort ${EFFORT_TONE[c.effort_label] || ""}`}
            title={c.effort_reason || "How much stretching, transposing and grid uncertainty building it costs"}>
            Effort: {c.effort_label}{c.effort_reason ? ` — ${c.effort_reason}` : ""}
          </span>
        )}
      </div>

      {/* Where the vocal goes: the bed's vacated slot in words, and the 8- or
          16-bar window worth building. Both are the server's. */}
      {(c.slot_reason || c.window_bars) && (
        <div className="pcx-side pcx-sideline pcx-slot">
          {c.slot_reason && (
            <span className="small"
              title={"Against the bed's own vocal: how close the incoming phrase starts land to the original's, "
                + "and the two sung registers. A bed nobody sang over is not scored on it"
                + (c.score_slot != null ? ` · slot ${Math.round(c.score_slot * 100)}` : "")
                + (c.dropin_reason && !c.dropin ? ` · not a Drop-in: ${c.dropin_reason}` : "")}>
              ⤓ {c.slot_reason}
            </span>
          )}
          {c.window_bars && (
            <span className="small muted mono"
              title="The window of this pairing where the two grids hold bar for bar, the vocal is sung and the bed's own vocal sang">
              best {c.window_bars} bars: vocal bar {c.vocal_window_bar + 1} over bed bar {c.bed_window_bar + 1}
            </span>
          )}
        </div>
      )}

      {/* The numbers behind the score, folded: most of the time the DO row, the
          harmony and the effort are the decision. */}
      <details className="pcx-details">
        <summary className="caps">Scores</summary>
        <div className="pcx-cols">
          <div className="pcx-meters">
            {metersOf(c).map(([name, tip, v]) => (
              <CompatMeter key={name} name={name}
                value={v == null || !Number.isFinite(Number(v)) ? null : Number(v)}
                title={`${tip}: ${v == null ? "not measured" : `${Math.round(v * 100)}%`}`} />
            ))}
          </div>
          <div className="pcx-side">
            <span className="muted small">{engine}</span>
            {/* The terms the score is a sum of: the section fit, then the track
                fit. Unmeasured is "—", never 0. */}
            <span className="muted small pcx-terms">
              {termsOf(c).map((t) => `${t.name} ${t.known ? Math.round(t.value * 100) : "—"}`).join(" · ")}
            </span>
            <span className="muted small pcx-terms">
              {songTermsOf(c).map((t) => `${t.name} ${t.known ? Math.round(t.value * 100) : "—"}`).join(" · ")}
            </span>
          </div>
        </div>
      </details>



      {rating && onReason && <WhyRow rating={rating} reasons={reasons} onReason={onReason} />}

      <div className="pcx-actions">
        <button className="btn-primary" onClick={onStudio} title="Open both tracks in Studio (O)">Open in Studio</button>
        {onNote && (
          <input className="pcx-note grow" value={draft}
            placeholder="Note — opener · use the 2nd chorus"
            onChange={(e) => setDraft(e.target.value)}
            onBlur={() => { if (draft.trim() !== (note || "")) onNote(draft.trim()); }}
            onKeyDown={(e) => {
              e.stopPropagation();
              if (e.key === "Enter" || e.key === "Escape") {
                if (e.key === "Escape") setDraft(note || "");
                e.currentTarget.blur();
              }
            }} />
        )}
        {!onNote && <span className="grow" />}
        {onHide && (
          <button className="ui-btn ghosted" onClick={onHide}
            aria-label="Hide"
            title="Hide this pair (h) — a display preference, never a verdict">
            ⊘
          </button>
        )}
      </div>
    </div>
  );
}

const DBL_CLICK_MS = 260;
// How long, and how far, a second click still belongs to the first.
const SECOND_CLICK_MS = 500;
const SECOND_CLICK_PX = 6;

// The reasons beside a verdict (never in place of one). `keys` shows the key
// that tags each one — q w e r… — on the row under a card just rated.
function WhyRow({ rating, reasons, onReason, keys = false }) {
  return (
    <div className="pcx-why"
      title="Why this rating? Never changes the verdict — it is what the scorer's terms get checked against">
      <span className="caps">WHY</span>
      {reasonsFor(rating).map((x, i) => (
        <button key={x.key} className={`pcx-reason ${x.tone}${reasons.includes(x.key) ? " on" : ""}`}
          onClick={() => onReason(x.key)}>
          {keys && REASON_KEYS[i] && <span className="kbd">{REASON_KEYS[i]}</span>}{x.label}
        </button>
      ))}
    </div>
  );
}
