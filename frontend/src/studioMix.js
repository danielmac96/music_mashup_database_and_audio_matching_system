// A mashup as it stands in Studio at the moment it is rated: which two sections
// it plays, and every lane's settings beside what was suggested. Pure, so the
// tests run it under Node (tests/test_studio_rating.py). The names are the
// server's (models.clean_studio_mix): they are stored, so add to them, never
// rename one.

const BED_STEMS = ["instrumental", "drums", "bass", "other", "full"];

/** The raw second of a lane's song that sounds at timeline second `t`. */
const songSecond = (lane, t) => (t - lane.offsetSec) * lane.rate;

/** The stretch of a lane's song heard inside `range` (timeline seconds), after
 *  its trim. Null when none of it is. `trim` is { cs, ce } in song seconds. */
export function heardOf(lane, trim, range) {
  const start = range ? Math.max(trim.cs, songSecond(lane, range.start)) : trim.cs;
  const end = range ? Math.min(trim.ce, songSecond(lane, range.end)) : trim.ce;
  return end > start ? { start, end } : null;
}

/** The section_index a heard stretch is mostly in. `armed` (the suggestion's
 *  own section) wins a tie, and stands when the song has no sections. */
export function sectionHeard(sections, heard, armed = null) {
  let best = armed, most = 0;
  for (const s of heard ? sections || [] : []) {
    if (s.section_index == null) continue;
    const over = Math.min(heard.end, s.end_sec) - Math.max(heard.start, s.start_sec);
    if (over > most + 1e-6 || (over > 0 && over >= most - 1e-6 && s.section_index === armed)) {
      best = s.section_index; most = over;
    }
  }
  return best;
}

/** The two lanes a rating is about when no suggested pair is open (a mashup
 *  built by hand, or several laid in a row): the first vocal and the first bed
 *  of another song heard inside the loop. */
export function handBuiltPair(lanes, trimOf, range) {
  if (!range) return null;
  const heard = lanes.filter((l) => !l.muted && heardOf(l, trimOf(l), range));
  const vocal = heard.find((l) => l.stem === "vocals");
  const bed = vocal && heard.find((l) => BED_STEMS.includes(l.stem) && l.songId !== vocal.songId);
  return bed ? { vocal, bed } : null;
}

const finalOf = (l, trim, range) => {
  const h = heardOf(l, trim, range);
  return { rate: l.rate, semitones: l.semitones, offset_sec: l.offsetSec,
           start_sec: h?.start ?? null, end_sec: h?.end ?? null, gain: l.gain,
           eq_low: l.eqLow || 0, eq_mid: l.eqMid || 0, eq_high: l.eqHigh || 0,
           duck_db: l.stem === "vocals" ? 0 : (l.duckDb || 0),
           hp_hz: l.hpHz || 0, lp_hz: l.lpHz || 0,
           fade_in: l.fadeIn || 0, fade_out: l.fadeOut || 0 };
};

/** What is saved with a rating.
 *
 *  `suggest(l)` is the panel's suggestion for a lane ({ rate, semitones, gain,
 *  hpHz }) and `place` is placementFor() at those rates: where the armed timing
 *  puts the two lanes, and the stretch it plays. Either may be missing; what
 *  was never suggested is null.
 *
 *  `timing` says how far the bed was moved in its own song: the bed second
 *  under the same vocal second, suggested and final. A few ms is a nudge; four
 *  beats is another bar. */
export function mixSettings({ lanes, vocal, bed, trimOf, range, place = null, suggest = null,
                              projectBpm = null, cross = null, armed = null }) {
  const sug = (l) => (place && suggest && (l.id === vocal.id || l.id === bed.id) ? suggest(l) : null);
  const at = (l) => (l.id === vocal.id ? place.vocal : place.bed);
  const suggestedOf = (l) => {
    const s = sug(l);
    if (!s) return null;
    const p = at(l), rate = s.rate ?? 1;
    const h = heardOf({ offsetSec: p.offsetSec, rate },
      { cs: p.clipStart ?? 0, ce: p.clipEnd ?? Infinity }, place.loop);
    return { rate: s.rate ?? null, semitones: s.semitones ?? null, offset_sec: p.offsetSec,
             start_sec: h?.start ?? null, end_sec: h?.end ?? null, gain: s.gain ?? null,
             eq_low: 0, eq_mid: 0, eq_high: 0, duck_db: 0,
             hp_hz: s.hpHz ?? null, lp_hz: 0, fade_in: 0, fade_out: 0 };
  };
  const sv = sug(vocal), sb = sug(bed);
  let timing = null;
  const v0 = sv ? songSecond({ offsetSec: place.vocal.offsetSec, rate: sv.rate ?? 1 }, place.loop.start)
    : heardOf(vocal, trimOf(vocal), range)?.start;
  if (v0 != null) {
    const now = songSecond(bed, vocal.offsetSec + v0 / vocal.rate);
    const was = sb ? songSecond({ offsetSec: place.bed.offsetSec, rate: sb.rate ?? 1 }, place.loop.start) : null;
    timing = { vocal_sec: v0, bed_sec: now, bed_sec_suggested: was,
               shift_sec: was == null ? null : now - was,
               shift_beats: was == null || !bed.bpm ? null : ((now - was) * bed.bpm) / 60 };
  }
  return {
    project_bpm: projectBpm, crossfade: cross,
    suggested_sections: armed ? { vocal: armed.vocal_section_idx ?? null, bed: armed.inst_section_idx ?? null } : null,
    timing,
    lanes: lanes.map((l) => ({
      role: l.id === vocal.id ? "vocal" : l.id === bed.id ? "bed" : "layer",
      song_id: l.songId, stem: l.stem, bpm: l.bpm ?? null, muted: Boolean(l.muted),
      suggested: suggestedOf(l), final: finalOf(l, trimOf(l), range) })),
  };
}

/** A pair you changed and then rated opens the way you rated it (readme
 *  §5.14). `rated` is GET /api/mashups/as-rated's answer; `vocal` and `bed`
 *  are the two lanes as the suggestion laid them ({ offsetSec, rate }), `loop`
 *  the suggestion's highlight and `dur` the vocal song's length. The vocal
 *  stays where it was laid; the bed moves so the bed second you heard under a
 *  vocal second meets it again, both take the keys you rated them in, and the
 *  highlight goes back over the vocal you heard (unless that was the whole
 *  song: nothing was looped). Null when there is nothing to move. */
export function asRatedPlacement(rated, vocal, bed, loop = null, dur = null) {
  if (!rated || !vocal || !bed) return null;
  const vr = vocal.rate || 1, br = bed.rate || 1;
  const vOff = vocal.offsetSec;
  let bOff = bed.offsetSec;
  if (rated.vocal_sec != null && rated.bed_sec != null) {
    bOff = vOff + rated.vocal_sec / vr - rated.bed_sec / br;
  }
  const s = rated.vocal_start_sec, e = rated.vocal_end_sec;
  let at = loop;
  if (s != null && e != null && e - s >= 1 && !(dur && e - s >= dur - 1)) {
    at = { start: vOff + s / vr, end: vOff + e / vr };
  }
  // Neither lane may hang off the front of the timeline (placementFor).
  const lead = Math.max(0, -Math.min(vOff, bOff));
  const keyOf = (v) => (v == null ? {} : { semitones: Math.round(v) });
  return {
    vocal: { offsetSec: vOff + lead, ...keyOf(rated.vocal_semitones) },
    bed: { offsetSec: bOff + lead, ...keyOf(rated.bed_semitones) },
    loop: at ? { start: at.start + lead, end: at.end + lead } : null,
  };
}

/** What you had changed, in words: "key", "key and bar", "key, bar and section". */
export function ratedChanges(changed) {
  const words = (changed || []).filter((c) => ["key", "bar", "section"].includes(c));
  if (words.length < 2) return words.join("");
  return `${words.slice(0, -1).join(", ")} and ${words[words.length - 1]}`;
}
