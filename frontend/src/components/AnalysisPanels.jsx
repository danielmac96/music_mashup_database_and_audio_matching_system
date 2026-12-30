import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { fmtAttr } from "../attributes";
import { camelotColor } from "../theme";

// What the Analysis tab was, folded into the screens that use it (master plan
// 3A). Two pieces:
//
// AttributesPanel — every attribute the analysis captures
// (analysis/attributes.py): coverage (measured / analysed tracks), a 24-bin
// histogram between the 1st and 99th percentile with the median (or the most
// common values for a category), the Library / Detail switches and a Filter
// action. It is the Library's "Columns & attributes ▾" picker. The switches
// are the saved visibility (PUT /attributes/visibility), so a column appears
// live. Nothing here recomputes anything.
//
// AnalyzerStatus — can Essentia and allin1 run here, are the models in place,
// is the cache on (GET /api/analysis/status). Shown in the Queue and Settings.

const BINS = 24;
const pct = (sorted, q) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(q * (sorted.length - 1))))];

// Per numeric attribute: p1, p99, median and a 24-bin histogram, from the
// `attrs` every track carries — the library already in memory.
export function libraryStats(tracks, catalogue) {
  const out = {};
  for (const a of catalogue) {
    if (a.kind !== "number") continue;
    const xs = [];
    for (const t of tracks) {
      const v = t.attrs?.[a.id];
      if (v != null && Number.isFinite(Number(v))) xs.push(Number(v));
    }
    if (!xs.length) continue;
    xs.sort((x, y) => x - y);
    const lo = pct(xs, 0.01), hi = pct(xs, 0.99);
    const hist = new Array(BINS).fill(0);
    const span = hi > lo ? hi - lo : 1;
    for (const x of xs) {
      if (x < lo || x > hi) continue;
      hist[Math.min(BINS - 1, Math.floor(((x - lo) / span) * BINS))] += 1;
    }
    out[a.id] = { lo, hi, median: pct(xs, 0.5), hist, n: xs.length };
  }
  return out;
}

const covColor = (p) => (p > 0.95 ? "var(--ok)" : p < 0.6 ? "var(--warn)" : "var(--muted)");

// GET /api/analysis/status, loaded once per mount, with a reload.
export function useAnalyzerStatus() {
  const [status, setStatus] = useState(null);
  const [error, setError] = useState(null);
  const load = useCallback(() => {
    api.getAnalysisStatus().then((d) => { setStatus(d); setError(null); })
      .catch((e) => setError(e.message));
  }, []);
  useEffect(() => { load(); }, [load]);
  return { status, error, reload: load };
}

// Essentia, allin1, the models and the cache: what can run here.
export function AnalyzerStatus({ status, error }) {
  if (error) return <div className="an-status"><div className="an-stat"><span className="caps">Status</span><span className="mono muted">unavailable: {error}</span></div></div>;
  if (!status) return null;
  const { analyzer: az, essentia, models } = status;
  const missing = models?.missing?.length || 0;
  const stems = status.analysed_stems || {};
  const emb = status.embeddings_coverage;
  const items = [
    ["Essentia", essentia.available ? (essentia.version || "yes") : "not installed",
      essentia.available ? `Key profile ${essentia.key_profile}, rhythm ${essentia.rhythm_method}` : "Essentia does not import here — see readme §1 to install it",
      essentia.available ? null : "var(--warn)"],
    ["Genre / mood models", models?.available ? "installed" : `${missing} files missing`,
      missing ? `Missing: ${models.missing.slice(0, 6).join(", ")}${missing > 6 ? "…" : ""} — fetched on first use` : `In ${models?.dir}`,
      models?.available ? null : "var(--warn)"],
    ["Cache", status.cache_enabled ? "on" : "off", "Re-analysing unchanged audio reuses stored results when the cache is on"],
    ["Analysed stems", String(Object.values(stems).reduce((a, n) => a + n, 0)),
      `Stems with a stored analysis: ${Object.entries(stems).map(([k, n]) => `${k} ${n}`).join(", ") || "none"}`],
    ...(emb ? [["Embeddings", `${emb.with}/${emb.total}`, "Analysed tracks with an EffNet embedding (the 'sounds like' neighbours)"]] : []),
    ...(status.segmentation ? [["allin1",
      status.segmentation.allin1?.available
        ? `${status.segmentation.allin1.model || ""} · ${status.segmentation.allin1.device}`
        : "not installed",
      status.segmentation.allin1?.available
        ? `allin1 ${status.segmentation.allin1.version || ""} cuts the sections`
        : `allin1 cannot run here (${status.segmentation.allin1?.missing || "not installed"}) — every track is cut by the Essentia fallback`,
      status.segmentation.blocked ? "var(--warn)" : null]] : []),
  ];
  return (
    <div className={`an-status${az.blocked ? " blocked" : ""}`}>
      {items.map(([k, v, tip, color, flex]) => (
        <div key={k} className="an-stat" title={tip} style={flex ? { flex } : undefined}>
          <span className="caps">{k}</span>
          <span className="mono" style={color ? { color } : undefined}>{v}</span>
        </div>
      ))}
      {az.blocked && (
        <div className="an-stat an-warn" style={{ flex: "3 1 280px" }}>
          <span className="caps">Blocked</span>
          <span>Essentia does not import here, so every analysis fails. On a Mac or Linux, install requirements-essentia.txt; on Windows, run the app in Docker or WSL2.</span>
        </div>
      )}
    </div>
  );
}

function Switch({ on, onClick, label, title }) {
  return (
    <button className={`an-switch${on ? " on" : ""}`} role="switch" aria-checked={on}
      aria-label={label} title={title} onClick={onClick}>
      <span />
    </button>
  );
}

export function AttributesPanel({ catalogue, categories, visibility, toggle, stats,
                                 filters = null, onFilter = null }) {
  const [q, setQ] = useState("");
  const [cat, setCat] = useState("");
  const [shownOnly, setShownOnly] = useState(false);
  const needle = q.trim().toLowerCase();
  const shown = (a) => visibility.library.includes(a.id) || visibility.detail.includes(a.id);
  const pass = (a) => (!needle || `${a.label} ${a.short} ${a.source}`.toLowerCase().includes(needle))
    && (!shownOnly || shown(a));
  const counts = Object.fromEntries(categories.map((c) => [c, catalogue.filter((a) => a.category === c && pass(a)).length]));
  const cats = categories.filter((c) => (!cat || c === cat) && counts[c] > 0);

  return (
    <>
      <div className="an-filters">
        <div className="an-search">
          <span className="glyph">⌕</span>
          <input value={q} onChange={(e) => setQ(e.target.value)} aria-label="Find an attribute"
            placeholder="Find an attribute or analyser" />
        </div>
        {categories.map((c) => (
          <button key={c} className={`an-chip${cat === c ? " on" : ""}`} aria-pressed={cat === c}
            onClick={() => setCat(cat === c ? "" : c)}>
            {c}<span className="mono n">{counts[c]}</span>
          </button>
        ))}
        <span className="grow" />
        <button className={`an-chip${shownOnly ? " on" : ""}`} aria-pressed={shownOnly}
          onClick={() => setShownOnly((v) => !v)}
          title="Only attributes switched on for the Library or Track detail">Shown somewhere</button>
      </div>
      <div className="an-table">
        <div className="an-inner">
          <div className="an-row an-headrow caps">
            <span>Attribute · analyser</span><span title="Tracks measured / tracks analysed">Coverage</span>
            <span>Distribution</span><span className="c">Library</span><span className="c">Detail</span>
            {onFilter && <span className="c">Filter</span>}
          </div>
          {cats.map((c) => (
            <div key={c}>
              <div className="an-cathead"><b>{c}</b><span className="mono muted">{counts[c]}</span></div>
              {catalogue.filter((a) => a.category === c && pass(a)).map((a) => {
                const cov = a.coverage || { n: 0, total: 0 };
                const p = cov.total ? cov.n / cov.total : 0;
                return (
                  <div key={a.id} className="an-row an-attr">
                    <div className="an-name" title={a.description}>
                      <span>{a.label}</span>
                      <span className="mono muted">{a.source}</span>
                    </div>
                    <div className="an-cov" title={`${cov.n} of ${cov.total} analysed tracks`}>
                      <span className="bar"><span style={{ width: `${Math.round(p * 100)}%`, background: covColor(p) }} /></span>
                      <span className="mono">{cov.n}/{cov.total}</span>
                    </div>
                    <Dist a={a} s={stats[a.id]} />
                    <div className="c"><Switch on={visibility.library.includes(a.id)}
                      onClick={() => toggle("library", a.id)} label={`Show ${a.label} in the Library`}
                      title="Add or remove this column in the Library table" /></div>
                    <div className="c"><Switch on={visibility.detail.includes(a.id)}
                      onClick={() => toggle("detail", a.id)} label={`Show ${a.label} on Track detail`}
                      title="Show on Track detail" /></div>
                    {onFilter && (
                      <div className="c">
                        <button className={`an-filterbtn${filters?.attrs?.[a.id] ? " on" : ""}`}
                          aria-pressed={!!filters?.attrs?.[a.id]}
                          disabled={!stats[a.id] && !a.dist?.top?.length}
                          title={filters?.attrs?.[a.id] ? "Remove this attribute's filter"
                            : a.kind === "number" ? "Filter the Library to tracks at or above the median"
                              : "Filter the Library to the most common value"}
                          onClick={() => onFilter(a, stats[a.id])}>
                          {filters?.attrs?.[a.id] ? "✓ On" : "＋"}</button>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          ))}
          {!cats.length && <div className="an-empty">No attribute matches.</div>}
        </div>
      </div>
    </>
  );
}

function Dist({ a, s }) {
  if (a.kind === "number" && s) {
    const max = Math.max(1, ...s.hist);
    const mid = Math.min(BINS - 1, Math.floor(((s.median - s.lo) / ((s.hi - s.lo) || 1)) * BINS));
    return (
      <div className="an-dist" title={`1st percentile ${fmtAttr(a, s.lo)} · median ${fmtAttr(a, s.median)} · 99th ${fmtAttr(a, s.hi)} · ${s.n} tracks`}>
        <div className="an-histwrap">
          <div className="an-hist">
            {s.hist.map((n, i) => (
              <span key={i} style={{ height: `${Math.max(2, (100 * n) / max)}%` }} className={i === mid ? "mid" : ""} />
            ))}
          </div>
          <div className="an-range mono"><span>{fmtAttr(a, s.lo, false)}</span><span>{fmtAttr(a, s.hi, false)}</span></div>
        </div>
        <span className="mono an-med">med {fmtAttr(a, s.median, false)}</span>
      </div>
    );
  }
  const top = a.dist?.top;
  if (top?.length) {
    return (
      <div className="an-dist">
        <div className="an-tops">
          {top.slice(0, 4).map((t) => (a.id === "key"
            ? <span key={t.label} className="an-top key" style={{ background: camelotColor(t.label) }}>{t.label}<span className="mono">{t.count}</span></span>
            : <span key={t.label} className="an-top">{t.label}<span className="mono">{t.count}</span></span>))}
        </div>
      </div>
    );
  }
  return <div className="an-dist muted small">not measured yet</div>;
}
