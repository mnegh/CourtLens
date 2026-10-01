import { useCallback, useEffect, useState } from "react";
import { api, RallyScore, ScoreData } from "../api";
import { FAR_COLOR, fmtTime, NEAR_COLOR, Toggle } from "./ui";

function setsWon(sets: Record<string, number[]>, side: "near" | "far"): number {
  const other = side === "near" ? "far" : "near";
  const a = sets[side] ?? [];
  const b = sets[other] ?? [];
  return a.filter((g, i) => g > (b[i] ?? 0)).length;
}

function rallyStyle(r: RallyScore, selected: boolean): React.CSSProperties {
  const base = r.winner === "near" ? "62,207,110" : "90,141,238";
  const confirmed = r.winner != null && r.winner_source === "manual";
  const style: React.CSSProperties = {
    flexGrow: Math.max(r.end_frame - r.start_frame, 1),
  };
  if (r.winner == null) {
    style.background = "rgba(255,255,255,.04)";
    style.border = selected
      ? "2px solid #d4f53a"
      : "1.5px dashed rgba(255,255,255,.22)";
    style.color = "#7c8172";
  } else {
    style.background = confirmed ? `rgba(${base},.5)` : `rgba(${base},.13)`;
    style.border = selected
      ? "2px solid #d4f53a"
      : confirmed
        ? `1px solid rgba(${base},.6)`
        : `1.5px dashed rgba(${base},.55)`;
    style.color = confirmed ? "#0e0f0c" : "#c9ccc0";
  }
  return style;
}

/** SCORE & RALLIES panel: rally strip with suggested-vs-confirmed winners,
 *  live derived scoreboard (event-sourced: edits recompute downstream). */
export default function ScoreRallies({
  clipId,
  fps,
  onSeek,
  refresh,
}: {
  refresh: number;
  clipId: string;
  fps: number;
  onSeek: (frame: number) => void;
}) {
  const [score, setScore] = useState<ScoreData | null>(null);
  const golden = score?.golden_point ?? true;
  const bestOf = score?.best_of ?? 3;
  const [saving, setSaving] = useState(false);
  const [selIdx, setSelIdx] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const reload = useCallback(() => {
    api
      .getScore(clipId)
      .then(setScore)
      .catch((e) => setError(String(e)));
  }, [clipId]);

  useEffect(reload, [reload, refresh]);

  const saveSettings = async (nextGolden: boolean, nextBestOf: number) => {
    if (saving) return;
    setSaving(true);
    setError(null);
    try {
      setScore(await api.updateScoreSettings(clipId, nextGolden, nextBestOf));
    } catch (e) {
      setError(String(e));
    } finally {
      setSaving(false);
    }
  };

  if (!score || score.rallies.length === 0) {
    return (
      <section className="section" data-screen-label="Score and rallies">
        <div className="section-pad">
          <h2 className="section-title">SCORE &amp; RALLIES</h2>
          <div className="panel-empty">
            {score?.stale ? "Analysis needs rebuilding. Run analysis if no job is active." : "No rallies segmented yet — run analysis first."}
          </div>
        </div>
      </section>
    );
  }

  const rallies = score.rallies;
  const sel = rallies[Math.min(selIdx, rallies.length - 1)];
  const confirmed = rallies.filter(
    (r) => r.winner != null && r.winner_source === "manual",
  ).length;
  const final = score.final;
  const selConfirmed = sel.winner != null && sel.winner_source === "manual";

  const setWinner = async (side: "near" | "far") => {
    setError(null);
    try {
      // clicking the already-confirmed side un-scores the rally
      const next = selConfirmed && sel.winner === side ? null : side;
      await api.updateRally(sel.id, next);
      reload();
    } catch (e) {
      setError(String(e));
    }
  };

  const winBtnCls = (side: "near" | "far") => {
    if (sel.winner !== side) return `win-btn ${side}`;
    return `win-btn ${side} ${selConfirmed ? "active" : "suggested"}`;
  };

  return (
    <section className="section section-pad" data-screen-label="Score and rallies">
      <div className="score-head">
        <h2 className="section-title">SCORE &amp; RALLIES</h2>
        <span className="section-sub num">
          {rallies.length} rallies · {confirmed} confirmed
        </span>
        <div className="spacer" />
        <Toggle on={golden} onToggle={() => saveSettings(!golden, bestOf)} label="Golden point" />
        <div className="seg">
          {[3, 5].map((n) => (
            <button
              key={n}
              className={bestOf === n ? "active" : ""}
              disabled={saving}
              onClick={() => saveSettings(golden, n)}
            >
              Best of {n}
            </button>
          ))}
        </div>
      </div>
      {error && <p className="error-text">{error}</p>}

      <div className="scoreboard">
        <div className="h name">PLAYER</div>
        <div className="h">SETS</div>
        <div className="h">GAMES</div>
        <div className="h pts">POINTS</div>

        <div className="side-name">
          <span className="dot" style={{ background: NEAR_COLOR }} />
          Near side
        </div>
        <div className="v sets num">{final ? setsWon(final.sets, "near") : 0}</div>
        <div className="v num">{final?.games.near ?? 0}</div>
        <div className="v pts num">{final?.points.near ?? "0"}</div>

        <div className="side-name row2">
          <span className="dot" style={{ background: FAR_COLOR }} />
          Far side
        </div>
        <div className="v sets row2 num">{final ? setsWon(final.sets, "far") : 0}</div>
        <div className="v row2 num">{final?.games.far ?? 0}</div>
        <div className="v pts row2 num">{final?.points.far ?? "0"}</div>
      </div>
      {final?.winner && (
        <div className="section-sub" style={{ marginBottom: 14 }}>
          Match: <strong>{final.winner}</strong> side wins
          {final.tiebreak ? " · tiebreak" : ""}
        </div>
      )}

      <div className="rally-strip">
        {rallies.map((r, i) => (
          <div
            key={r.id}
            className="rally-seg"
            style={rallyStyle(r, i === selIdx)}
            title={`Rally ${i + 1} · ${fmtTime(r.start_frame, fps)}–${fmtTime(r.end_frame, fps)}`}
            onClick={() => {
              setSelIdx(i);
              onSeek(r.start_frame);
            }}
          >
            <span className="num">{i + 1}</span>
          </div>
        ))}
      </div>
      <div className="rally-legend-row">
        <span className="legend">
          <span
            className="sq"
            style={{ width: 12, height: 10, borderRadius: 3, background: "rgba(62,207,110,.55)" }}
          />
          confirmed winner
        </span>
        <span className="legend">
          <span
            className="sq"
            style={{
              width: 12,
              height: 10,
              borderRadius: 3,
              border: "1.5px dashed rgba(62,207,110,.6)",
              background: "rgba(62,207,110,.12)",
            }}
          />
          suggested — confirm below
        </span>
      </div>

      <div className="rally-detail">
        <div className="title num">RALLY {selIdx + 1}</div>
        <span className="section-sub num">
          {fmtTime(sel.start_frame, fps)} – {fmtTime(sel.end_frame, fps)} · frames{" "}
          {sel.start_frame}–{sel.end_frame}
        </span>
        <button className="btn-ghost" onClick={() => onSeek(sel.start_frame)}>
          ▶ Seek
        </button>
        <div className="spacer" />
        <span
          style={{
            fontSize: 12,
            color: selConfirmed ? NEAR_COLOR : sel.winner ? "#ffd84d" : "#7c8172",
          }}
        >
          {selConfirmed
            ? "winner confirmed"
            : sel.winner
              ? `suggested: ${sel.winner} — confirm or flip`
              : "unscored — pick a winner"}
        </span>
        <div style={{ display: "flex", gap: 8 }}>
          <button className={winBtnCls("near")} onClick={() => setWinner("near")}>
            <span className="dot" style={{ background: NEAR_COLOR }} />
            Near won
          </button>
          <button className={winBtnCls("far")} onClick={() => setWinner("far")}>
            <span className="dot" style={{ background: FAR_COLOR }} />
            Far won
          </button>
        </div>
      </div>
      <div className="court-note" style={{ marginTop: 10 }}>
        Suggested winners come from where the last bounce landed — single-camera
        calls are unreliable, so confirm or flip each rally, then re-render to
        burn the scoreboard into the video.
      </div>
    </section>
  );
}
