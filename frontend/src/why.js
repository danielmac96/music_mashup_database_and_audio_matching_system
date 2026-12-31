// The "Why this pair" bar on a pair card (readme §3), and the scoped dock's
// vocal-pairs-first order. The bar reads the server's own per-term values off
// the row and the weights the row was ranked with (the listing's `tune`); it
// explains a rank and never computes one. At those weights its parts add up to
// the row's stored total (tests/test_why_bar.py runs this file against the
// route).

// The five song-level match terms: settings key → the row's column.
export const MATCH_TERMS = [
  ["bpm_score", "score_bpm", "Tempo"],
  ["key_score", "score_key", "Key / harmony"],
  ["energy_score", "score_energy", "Energy"],
  ["timbre_score", "score_timbre", "Timbre"],
  ["collision_score", "score_collision", "Room (collision)"],
];

// config.current_match_weights: non-negative, normalised to sum to 1 (all
// zeros → the given fallback), then config._for_combo: on the vocal path
// timbre's weight moves to collision.
export function matchWeightsFor(raw, comboType, fallback = raw) {
  const out = {};
  let total = 0;
  for (const [k] of MATCH_TERMS) {
    out[k] = Math.max(0, Number(raw?.[k]) || 0);
    total += out[k];
  }
  if (total <= 0) return matchWeightsFor(fallback, comboType, fallback);
  for (const [k] of MATCH_TERMS) out[k] /= total;
  if (comboType === "vocal_over_instrumental") {
    out.collision_score += out.timbre_score;
    out.timbre_score = 0;
  }
  return out;
}

// A dock scoped to one track lists its vocal pairs before any
// instrumental-over-instrumental row, whatever the order (the server's own
// leading key for a scoped list, database/models.get_candidates_enriched).
// Stable: inside each half the order it was given is kept.
export function vocalPairsFirst(rows) {
  const inst = (r) => (r.combo_type && r.combo_type !== "vocal_over_instrumental" ? 1 : 0);
  return rows.map((r, i) => [r, i]).sort((a, b) => inst(a[0]) - inst(b[0]) || a[1] - b[1])
    .map(([r]) => r);
}

// What drove a rank, for the "Why this pair" bar: the share of the rule's
// total that came from the match terms, the section fit, the slot, the original
// match and the effort discount, plus the learned adjustment (score_total − score_rule).
export function whyTerms(row, base) {
  if (!base || row.score_total == null) return null;
  const mw = matchWeightsFor(base.match, row.combo_type);
  let whole = 0;
  for (const [k, col] of MATCH_TERMS) whole += mw[k] * (Number(row[col]) || 0);
  const section = row.score_section;
  const matchPart = section == null ? whole : (1 - base.section) * whole;
  const sectionPart = section == null ? 0 : base.section * section;
  const effortPart = -(matchPart + sectionPart) * base.effort * (Number(row.score_effort) || 0);
  const slotPart = section == null || row.score_slot == null ? 0
    : base.section * (1 - (base.original || 0)) * base.slot * row.score_slot;
  const originalPart = section == null || row.score_original == null ? 0
    : base.section * (base.original || 0) * row.score_original;
  const learned = row.score_rule != null ? row.score_total - row.score_rule : 0;
  return { match: matchPart, section: sectionPart - slotPart - originalPart, slot: slotPart,
           original: originalPart, effort: effortPart, learned, total: row.score_total };
}
