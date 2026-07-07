import { useCallback, useEffect, useState } from "react";
import { api, Clip, ScoreData, ScoreSnapshot } from "../api";

function fmtScore(s: ScoreSnapshot | null): string {
  if (!s) return "–";
  const sets =
    s.sets.near.length > 0
      ? s.sets.near.map((g, i) => `${g}-${s.sets.far[i]}`).join(" ") + "  "
      : "";
  return `${sets}${s.games.near}-${s.games.far}  ${s.points.near}:${s.points.far}${s.tiebreak ? " (TB)" : ""}`;
}

/** Score tab: rally list with one-click winner editing; score recomputes
 *  downstream automatically (event-sourced). */
export default function ScorePanel({
  clip,
  onSeek,
}: {
  clip: Clip;
  onSeek?: (frame: number) => void;
}) {
  const [score, setScore] = useState<ScoreData | null>(null);
  const [goldenPoint, setGoldenPoint] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const reload = useCallback(() => {
    api.getScore(clip.id, goldenPoint).then(setScore).catch((e) => setError(String(e)));
  }, [clip.id, goldenPoint]);

  useEffect(reload, [reload]);

  const setWinner = async (rallyId: string, winner: "near" | "far" | null) => {
    setError(null);
    try {
      await api.updateRally(rallyId, winner);
      reload();
    } catch (e) {
      setError(String(e));
    }
  };

  if (!score) return <p className="empty">Run analysis first to segment rallies.</p>;

  return (
    <div>
      <div className="score-header">
        <span className="score-final">
          {score.final?.winner
            ? `Match: ${score.final.winner.toUpperCase()} wins`
            : `Score: ${fmtScore(score.final)}`}
        </span>
        <label className="clip-details">
          <input
            type="checkbox"
            checked={goldenPoint}
            onChange={(e) => setGoldenPoint(e.target.checked)}
          />{" "}
          golden point
        </label>
        <button className="linkish" onClick={reload}>refresh</button>
      </div>
      {error && <p className="calib-error">{error}</p>}
      {score.rallies.length === 0 && (
        <p className="empty">No rallies segmented in this clip yet.</p>
      )}
      <table className="shots-table score-table">
        <thead>
          <tr>
            <th>#</th><th>Frames</th><th>Winner</th><th>Score after</th>
          </tr>
        </thead>
        <tbody>
          {score.rallies.map((r) => (
            <tr key={r.id}>
              <td>
                <button className="linkish" onClick={() => onSeek?.(r.start_frame)}>
                  {r.index + 1}
                </button>
              </td>
              <td className="clip-details">
                {r.start_frame}–{r.end_frame}
              </td>
              <td>
                <div className="winner-toggle">
                  {(["near", "far"] as const).map((side) => (
                    <button
                      key={side}
                      className={r.winner === side ? "side active" : "side"}
                      onClick={() => setWinner(r.id, r.winner === side ? null : side)}
                    >
                      {side}
                    </button>
                  ))}
                  {r.winner && r.winner_source === "auto" && (
                    <span className="clip-details" title="auto-suggested — click to confirm/flip">
                      ?
                    </span>
                  )}
                  {r.winner && r.winner_source === "manual" && (
                    <span className="clip-details">✎</span>
                  )}
                </div>
              </td>
              <td className="clip-details">{fmtScore(r.score_after)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="clip-details">
        Auto-suggested winners (?) come from where the last bounce landed —
        single-camera calls are unreliable, so confirm or flip each rally, then
        “Re-render effects” in Analysis to burn the scoreboard into the video.
      </p>
    </div>
  );
}
