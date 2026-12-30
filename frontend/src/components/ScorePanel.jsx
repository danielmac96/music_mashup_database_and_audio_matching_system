import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { toast } from "../toast";
import { MATCH_PRESETS, loadPresetIdx, savePresetIdx } from "../matchPresets";
import { requestRescore } from "../rescore";

// Settings' scoring controls: run Score library at a match width, and bring
// back what was hidden. The weights and gates behind the score are settings
// (readme §4), not sliders: your verdicts move the ranking (readme §5.8).

export function ScorePanel() {
  const [error, setError] = useState(null);
  const [presetIdx, setPresetIdxState] = useState(loadPresetIdx);
  const setPresetIdx = (i) => { setPresetIdxState(i); savePresetIdx(i); };
  // Hidden pairs and excluded tracks are suppressed by the SQL, so without a
  // count and a way back the only record that they exist is the rows missing
  // from the dock.
  const [hiddenCount, setHiddenCount] = useState(0);

  const refreshHidden = useCallback(() => {
    api.getHidden()
      .then((d) => setHiddenCount((d.pairs?.length || 0) + (d.tracks?.length || 0)))
      .catch(() => {});
  }, []);
  useEffect(() => { refreshHidden(); }, [refreshHidden]);

  // One scoring job for the whole app: useFreshness (mounted in App) runs it
  // with the width chosen here, shows its progress on the dock's pill and
  // reloads the dock when it lands.
  const startScoring = () => requestRescore();

  const unhideAll = async () => {
    try {
      const d = await api.getHidden();
      await Promise.all([
        ...(d.pairs || []).map((x) => api.unhidePair(x.vocal_song_id, x.inst_song_id)),
        ...(d.tracks || []).map((t) => api.includeTrack(t.song_id)),
      ]);
      refreshHidden();
      toast("Restored every hidden pair and excluded track");
    } catch (e) {
      setError(e.message);
    }
  };

  return (
    <div className="ml-panel">
      <div className="ml-head">
        <h3>Score library</h3>
      </div>
      <div style={{ display: "flex", gap: 8, alignItems: "center",
                    padding: "4px 0 10px" }}>
        <button className="btn" onClick={startScoring}
          title="Re-score every pair — progress shows on the pair dock">
          ↻ Score library
        </button>
        <button className="mini-btn"
          title="Pre-filter width used by 'Score library' — re-score to apply"
          onClick={() => setPresetIdx((presetIdx + 1) % MATCH_PRESETS.length)}>
          {MATCH_PRESETS[presetIdx].label} match
        </button>
        {hiddenCount > 0 && (
          <button className="mini-btn" onClick={unhideAll}
            title="Hidden pairs and excluded tracks are filtered out of the pair dock">
            restore {hiddenCount} hidden
          </button>
        )}
      </div>
      {error && <div className="error-text" style={{ marginBottom: 8 }}>{error}</div>}
    </div>
  );
}
