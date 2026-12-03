import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  api,
  CalibrationData,
  Clip,
  ClipStats,
  CourtSpec,
  EventData,
  HighlightsManifest,
  Job,
  PlacementGrid,
  PlayersData,
  ReviewData,
  ShotData,
  SpeedSummary,
  TrackData,
} from "../api";
import CourtCard from "./CourtCard";
import ScoreRallies from "./ScoreRallies";
import TrajectoryComparison from "./TrajectoryComparison";
import {
  confTier,
  FAR_COLOR,
  fmtSeconds,
  fmtTime,
  NEAR_COLOR,
  PLAYER_COLORS,
  PLAYER_TAGS,
  Seg,
  Toggle,
} from "./ui";

/* ---------------- shot table ---------------- */

function ShotRow({
  shot,
  idx,
  selected,
  onPick,
}: {
  shot: ShotData;
  idx: number;
  selected: boolean;
  onPick: () => void;
}) {
  const s = shot;
  const tier = confTier(s.confidence);
  const stroke = s.stroke && s.stroke !== "unknown" ? s.stroke : null;
  const spin = s.spin && s.spin !== "unknown" ? s.spin : null;

  let speedMain = "—";
  let speedUnit = "";
  let speedNote: string | null = null;
  let speedFg = "#7c8172";
  if (s.speed_kmh_3d != null) {
    speedMain = String(Math.round(s.speed_kmh_3d));
    speedUnit = "km/h";
    speedFg = "#e9ebe2";
  } else if (s.speed_kmh != null) {
    speedMain = String(Math.round(s.speed_kmh));
    speedUnit = "km/h";
    speedNote = "2D estimate";
  } else if (s.speed_px_s != null) {
    speedMain = String(Math.round(s.speed_px_s));
    speedUnit = "px/s";
    speedNote = "pixel track";
  }

  return (
    <div
      className={selected ? "shot-grid shot-row selected" : "shot-grid shot-row"}
      onClick={onPick}
    >
      <div className="idx num">{idx + 1}</div>
      <div>{s.is_serve && <span className="serve-pill">SERVE</span>}</div>
      <div className="cell-player">
        <span
          className="dot"
          style={{ background: s.player === "far" ? FAR_COLOR : NEAR_COLOR }}
        />
        <span>{s.player ?? "—"}</span>
      </div>
      <div className="cell-stroke">
        <span className={stroke ? "" : "na"}>{stroke ?? "—"}</span>
        {stroke && s.stroke_confidence != null && (
          <span className="pill">{confTier(s.stroke_confidence).label}</span>
        )}
      </div>
      <div className="cell-speed">
        <span className="main num" style={{ color: speedFg }}>
          {speedMain}
        </span>
        {speedUnit && <span className="unit">{speedUnit}</span>}
        {speedNote && <span className="note">{speedNote}</span>}
      </div>
      <div className="cell-spin">
        <span className={spin ? "" : "na"} style={{ color: spin ? "#c9ccc0" : undefined }}>
          {spin ?? "—"}
        </span>
        {spin && s.spin_confidence != null && (
          <span className="pill">{confTier(s.spin_confidence).label}</span>
        )}
      </div>
      <div className={s.net_clearance_m != null ? "cell-net num" : "cell-net na"}>
        {s.net_clearance_m != null
          ? `${Math.round(s.net_clearance_m * 100)} cm`
          : "—"}
      </div>
      <div className="cell-conf">
        <span className="dot" style={{ background: tier.dot }} />
        <span>{tier.label}</span>
      </div>
    </div>
  );
}

/* ---------------- match stats rail ---------------- */

function speedOf(s: SpeedSummary | undefined) {
  return {
    max: s?.max_kmh_3d ?? s?.max_kmh,
    avg: s?.avg_kmh_3d ?? s?.avg_kmh,
  };
}

const PLACE_DEPTHS = ["short", "mid", "deep"]; // net at top
const PLACE_LANES = ["left", "center", "right"];

function hexAlpha(hex: string, a: number) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
}

function PlacementBox({
  label,
  grid,
  color,
}: {
  label: string;
  grid: PlacementGrid;
  color: string;
}) {
  const counts = PLACE_DEPTHS.map((d) =>
    PLACE_LANES.map((l) => grid[`${d}/${l}`] ?? 0),
  );
  const max = Math.max(1, ...counts.flat());
  return (
    <div className="place-box">
      <div className="place-title">
        <span className="dot" style={{ background: color }} />
        {label}
      </div>
      <div className="place-grid">
        {counts.flatMap((row, ri) =>
          row.map((n, ci) => (
            <div
              key={`${ri}-${ci}`}
              className="place-cell num"
              style={{ background: hexAlpha(color, n ? 0.15 + 0.6 * (n / max) : 0.05) }}
            >
              {n || ""}
            </div>
          )),
        )}
      </div>
      {(grid.own_half ?? 0) > 0 && (
        <div className="place-own num">own half: {grid.own_half}</div>
      )}
    </div>
  );
}

function MatchStats({
  stats,
  shots,
  rallyCount,
}: {
  stats: ClipStats | null;
  shots: ShotData[];
  rallyCount: number | null;
}) {
  const all = speedOf(stats?.shots);
  const cards: { label: string; value: string; unit: string; accent?: boolean }[] = [];
  if (all.max != null)
    cards.push({ label: "MAX SHOT SPEED", value: String(Math.round(all.max)), unit: "km/h", accent: true });
  if (all.avg != null)
    cards.push({ label: "AVG SHOT SPEED", value: String(Math.round(all.avg)), unit: "km/h" });
  cards.push({
    label: "SHOTS",
    value: String(stats?.shots.count ?? shots.length),
    unit: "",
  });
  cards.push({
    label: "SERVES",
    value: String(stats?.serves.count ?? shots.filter((s) => s.is_serve).length),
    unit: "",
  });
  const serve = speedOf(stats?.serves);
  if (serve.max != null)
    cards.push({
      label: "MAX SERVE SPEED",
      value: String(Math.round(serve.max)),
      unit: "km/h",
    });
  if (stats?.serves.box_calls)
    cards.push({
      label: "SERVES IN BOX",
      value: `${stats.serves.in_box ?? 0}/${stats.serves.box_calls}`,
      unit: "",
    });
  if (stats?.shots.avg_net_clearance_m != null)
    cards.push({
      label: "AVG NET CLEARANCE",
      value: String(Math.round(stats.shots.avg_net_clearance_m * 100)),
      unit: "cm",
    });
  if (rallyCount != null)
    cards.push({ label: "RALLIES", value: String(rallyCount), unit: "" });

  const near = speedOf(stats?.by_player.near);
  const far = speedOf(stats?.by_player.far);
  const rows: { label: string; near: number | null; far: number | null; fmt: (v: number) => string }[] = [
    { label: "avg speed", near: near.avg ?? null, far: far.avg ?? null, fmt: (v: number) => String(Math.round(v)) },
    { label: "max speed", near: near.max ?? null, far: far.max ?? null, fmt: (v: number) => String(Math.round(v)) },
    {
      label: "shots",
      near: stats?.by_player.near?.count ?? null,
      far: stats?.by_player.far?.count ?? null,
      fmt: (v: number) => String(v),
    },
    {
      label: "distance",
      near: stats?.movement?.near?.distance_m ?? null,
      far: stats?.movement?.far?.distance_m ?? null,
      fmt: (v: number) => `${Math.round(v)} m`,
    },
  ].filter((r) => r.near != null || r.far != null);

  return (
    <section className="section section-pad" data-screen-label="Match stats">
      <h2 className="section-title" style={{ marginBottom: 14 }}>
        MATCH STATS
      </h2>
      <div className="stat-grid">
        {cards.map((c) => (
          <div className="stat-card" key={c.label}>
            <div className="label">{c.label}</div>
            <div className="value-row">
              <span
                className="value num"
                style={{ color: c.accent ? "#d4f53a" : "#e9ebe2" }}
              >
                {c.value}
              </span>
              {c.unit && <span className="unit">{c.unit}</span>}
            </div>
          </div>
        ))}
      </div>

      {rows.length > 0 && (
        <div className="player-split">
          <div className="head">PER PLAYER · NEAR VS FAR</div>
          {rows.map((r) => {
            const m = Math.max(r.near ?? 0, r.far ?? 0, 1e-6);
            return (
              <div className="split-row" key={r.label}>
                <span className="label">{r.label}</span>
                <div className="split-bar rtl">
                  <div
                    style={{
                      width: `${((r.near ?? 0) / m) * 100}%`,
                      background: NEAR_COLOR,
                    }}
                  />
                </div>
                <span className="val num">{r.near != null ? r.fmt(r.near) : "—"}</span>
                <div className="split-bar">
                  <div
                    style={{
                      width: `${((r.far ?? 0) / m) * 100}%`,
                      background: FAR_COLOR,
                    }}
                  />
                </div>
                <span className="val num" style={{ textAlign: "right" }}>
                  {r.far != null ? r.fmt(r.far) : "—"}
                </span>
              </div>
            );
          })}
          <div className="split-legend">
            <span className="legend">
              <span className="dot" style={{ background: NEAR_COLOR }} />
              near
            </span>
            <span className="legend">
              far
              <span className="dot" style={{ background: FAR_COLOR }} />
            </span>
          </div>
        </div>
      )}

      {stats?.by_player_id && Object.keys(stats.by_player_id).length > 0 && (
        <div className="player-split">
          <div className="head">PER PLAYER · IDENTITY</div>
          <div className="pid-row pid-head num">
            <span />
            <span>shots</span>
            <span>avg</span>
            <span>max</span>
            <span>dist</span>
            <span className="pid-strokes">strokes</span>
          </div>
          {Object.entries(stats.by_player_id).map(([pid, p]) => {
            const avg = p.avg_kmh_3d ?? p.avg_kmh;
            const max = p.max_kmh_3d ?? p.max_kmh;
            const dist = stats.movement?.players?.[pid]?.distance_m;
            const mix = p.strokes
              ? Object.entries(p.strokes)
                  .sort((a, b) => b[1] - a[1])
                  .map(([st, n]) => `${n} ${st.slice(0, 2)}`)
                  .join(" · ")
              : "";
            return (
              <div className="pid-row num" key={pid}>
                <span className="pid-tag">
                  <span
                    className="dot"
                    style={{ background: PLAYER_COLORS[pid] ?? "#888" }}
                  />
                  {PLAYER_TAGS[pid] ?? pid}
                </span>
                <span>{p.count}</span>
                <span>{avg != null ? Math.round(avg) : "—"}</span>
                <span>{max != null ? Math.round(max) : "—"}</span>
                <span>{dist != null ? `${Math.round(dist)} m` : "—"}</span>
                <span className="pid-strokes">{mix || "—"}</span>
              </div>
            );
          })}
        </div>
      )}
      {stats?.placement && (
        <div className="player-split">
          <div className="head">SHOT PLACEMENT · WHERE EACH SIDE LANDS THE BALL</div>
          <div className="place-row">
            {(["near", "far"] as const).map((side) =>
              stats.placement!.sides[side] ? (
                <PlacementBox
                  key={side}
                  label={side}
                  grid={stats.placement!.sides[side]}
                  color={side === "near" ? NEAR_COLOR : FAR_COLOR}
                />
              ) : null,
            )}
          </div>
          {stats.placement.players && (
            <div className="place-row">
              {Object.entries(stats.placement.players).map(([pid, g]) => (
                <PlacementBox
                  key={pid}
                  label={PLAYER_TAGS[pid] ?? pid}
                  grid={g}
                  color={PLAYER_COLORS[pid] ?? "#888"}
                />
              ))}
            </div>
          )}
          <div className="court-note">
            Landing zones on the opponent half — net edge at the top, back of
            the court at the bottom.
          </div>
        </div>
      )}
      {!stats && (
        <div className="court-note" style={{ marginTop: 12 }}>
          Calibrate the clip to unlock speeds, placement and movement stats.
        </div>
      )}
    </section>
  );
}

/* ---------------- review queue ---------------- */

const TYPE_LABEL: Record<string, string> = {
  hit: "hit",
  floor_bounce: "floor bounce",
  wall_bounce: "wall bounce",
};

/** Physics-flagged events, one decision at a time.
 *
 * Every decision is a training row (see pipeline/review.py for why the
 * queue is rule-driven and not confidence-driven), so the fast path is the
 * keyboard: Y confirm, X reject, 1/2/3 re-type, N skip, J/K move. */
function ReviewQueue({
  clipId,
  fps,
  reloadKey,
  onSeek,
  onReviewed,
}: {
  clipId: string;
  fps: number;
  reloadKey: number;
  onSeek: (frame: number) => void;
  onReviewed: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [data, setData] = useState<ReviewData | null>(null);
  const [i, setI] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .reviewQueue(clipId)
      .then((d) => {
        setData(d);
        setI(0);
      })
      .catch(() => setData(null));
  }, [clipId, reloadKey]);

  const flags = data?.flags ?? [];
  const cur = flags[Math.min(i, flags.length - 1)] ?? null;
  const curId = cur?.event_id;

  useEffect(() => {
    if (open && cur) onSeek(cur.frame);
    // seek on item change only — not on every parent re-render
  }, [open, curId]); // eslint-disable-line react-hooks/exhaustive-deps

  const resolve = useCallback(
    async (fn: () => Promise<unknown>) => {
      if (!cur || busy) return;
      setBusy(true);
      setError(null);
      try {
        await fn();
        setData((d) =>
          d
            ? {
                ...d,
                flags: d.flags.filter((f) => f.event_id !== cur.event_id),
                reviewed: d.reviewed + 1,
              }
            : d,
        );
        onReviewed();
      } catch (e) {
        setError(String(e));
      } finally {
        setBusy(false);
      }
    },
    [cur, busy, onReviewed],
  );

  const move = useCallback(
    (d: number) => setI((v) => Math.max(0, Math.min(v + d, flags.length - 1))),
    [flags.length],
  );

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null;
      if (el && /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName)) return;
      if (!cur) return;
      const k = e.key.toLowerCase();
      const retype = { "1": "hit", "2": "floor_bounce", "3": "wall_bounce" }[
        e.key
      ];
      if (k === "y") resolve(() => api.confirmEvent(cur.event_id));
      else if (k === "x") resolve(() => api.rejectEvent(cur.event_id));
      else if (retype && cur)
        resolve(() => api.updateEvent(cur.event_id, { type: retype }));
      else if (k === "n") move(1);
      else if (k === "j") move(1);
      else if (k === "k") move(-1);
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, cur, resolve, move]);

  const done = data ? data.reviewed : 0;
  return (
    <section className="section" data-screen-label="Review queue">
      <div className="editor-head" onClick={() => setOpen(!open)}>
        <span className="chev">{open ? "▾" : "▸"}</span>
        <h2 className="section-title">REVIEW QUEUE</h2>
        <span className="section-sub num">
          {flags.length} flagged · {done} labelled
        </span>
        <div className="spacer" />
        {flags.length === 0 && data && (
          <span className="chip">nothing to review</span>
        )}
      </div>
      {open && data && (
        <div className="editor-body">
          {error && <p className="error-text">{error}</p>}
          <div className="review-counts">
            {Object.entries(data.counts).map(([reason, n]) => (
              <span className="chip" key={reason} title={data.reasons[reason]}>
                {reason.replace(/_/g, " ")} {n}
              </span>
            ))}
          </div>
          {cur ? (
            <>
              <div className="review-current">
                <span className="num">f {cur.frame}</span>
                <span className={`btn-event ${cur.type.split("_")[0]}`}>
                  {TYPE_LABEL[cur.type]}
                </span>
                <span className="review-reason">
                  {data.reasons[cur.reason] ?? cur.reason}
                </span>
                <span className="section-sub">{cur.detail}</span>
                <span className="time num">{fmtTime(cur.frame, fps)}</span>
              </div>
              <div className="editor-add-row">
                <button
                  className="btn-event"
                  disabled={busy}
                  onClick={() => resolve(() => api.confirmEvent(cur.event_id))}
                >
                  ✓ correct (Y)
                </button>
                <button
                  className="btn-event"
                  disabled={busy}
                  onClick={() => resolve(() => api.rejectEvent(cur.event_id))}
                >
                  ✕ didn't happen (X)
                </button>
                {(["hit", "floor_bounce", "wall_bounce"] as const).map(
                  (t, n) =>
                    t !== cur.type && (
                      <button
                        key={t}
                        className={`btn-event ${t.split("_")[0]}`}
                        disabled={busy}
                        onClick={() =>
                          resolve(() =>
                            api.updateEvent(cur.event_id, { type: t }),
                          )
                        }
                      >
                        → {TYPE_LABEL[t]} ({n + 1})
                      </button>
                    ),
                )}
                <div className="spacer" />
                <button className="btn-event" onClick={() => move(1)}>
                  skip (N)
                </button>
              </div>
              <div className="editor-list">
                {flags.slice(Math.max(0, i - 2), i + 8).map((f) => (
                  <div
                    className={`editor-row${
                      f.event_id === cur.event_id ? " review-sel" : ""
                    }`}
                    key={f.event_id}
                  >
                    <button
                      className="f num"
                      onClick={() => {
                        const at = flags.findIndex(
                          (g) => g.event_id === f.event_id,
                        );
                        if (at >= 0) setI(at);
                      }}
                    >
                      f {f.frame}
                    </button>
                    <span>{TYPE_LABEL[f.type]}</span>
                    <span className="section-sub">
                      {f.reason.replace(/_/g, " ")}
                    </span>
                    <span className="time num">{fmtTime(f.frame, fps)}</span>
                  </div>
                ))}
              </div>
            </>
          ) : (
            <p className="section-sub">
              No flagged events left on this clip — every physics violation
              has a human decision on it.
            </p>
          )}
        </div>
      )}
    </section>
  );
}

/* ---------------- event editor ---------------- */

function EventEditor({
  clipId,
  events,
  frame,
  fps,
  dirty,
  onEdited,
}: {
  clipId: string;
  events: EventData[];
  frame: number;
  fps: number;
  dirty: boolean;
  onEdited: (seekTo?: number) => void;
}) {
  const [open, setOpen] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const act = async (fn: () => Promise<unknown>) => {
    setError(null);
    try {
      await fn();
      onEdited();
    } catch (e) {
      setError(String(e));
    }
  };

  return (
    <section className="section" data-screen-label="Event editor">
      <div className="editor-head" onClick={() => setOpen(!open)}>
        <span className="chev">{open ? "▾" : "▸"}</span>
        <h2 className="section-title">EVENT EDITOR</h2>
        <span className="section-sub num">{events.length} detected · power-user</span>
        <div className="spacer" />
        {dirty && <span className="chip warn">edited — re-render to update video</span>}
      </div>
      {open && (
        <div className="editor-body">
          {error && <p className="error-text">{error}</p>}
          <div className="editor-add-row">
            <span className="section-sub num">Add at frame {frame}:</span>
            <button
              className="btn-event hit"
              onClick={() => act(() => api.createEvent(clipId, frame, "hit"))}
            >
              + hit
            </button>
            <button
              className="btn-event floor"
              onClick={() => act(() => api.createEvent(clipId, frame, "floor_bounce"))}
            >
              + floor bounce
            </button>
            <button
              className="btn-event wall"
              onClick={() => act(() => api.createEvent(clipId, frame, "wall_bounce"))}
            >
              + wall bounce
            </button>
          </div>
          <div className="editor-list">
            {events.map((e) => {
              const tier = confTier(e.source === "manual" ? null : e.confidence);
              return (
                <div className="editor-row" key={e.id}>
                  <button className="f num" onClick={() => onEdited(e.frame)}>
                    f {e.frame}
                  </button>
                  <select
                    value={e.type}
                    onChange={(ev) =>
                      act(() => api.updateEvent(e.id, { type: ev.target.value }))
                    }
                  >
                    <option value="hit">hit</option>
                    <option value="floor_bounce">floor bounce</option>
                    <option value="wall_bounce">wall bounce</option>
                  </select>
                  <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <span
                      className="dot"
                      style={{ width: 7, height: 7, background: tier.dot }}
                    />
                    <span style={{ fontSize: 11, fontWeight: 600, color: "#7c8172" }}>
                      {tier.label}
                    </span>
                  </span>
                  <span>
                    {e.source === "auto" ? (
                      <span className="src-auto">auto</span>
                    ) : (
                      <span className="src-manual">
                        {e.source.toUpperCase()}
                      </span>
                    )}
                  </span>
                  <span className="time num">{fmtTime(e.frame, fps)}</span>
                  {e.source === "manual" ? (
                    <button
                      className="del"
                      title="Delete this manual event"
                      onClick={() => act(() => api.deleteEvent(e.id))}
                    >
                      ✕
                    </button>
                  ) : (
                    // rejecting keeps the row as a negative training example
                    // and stops re-analysis re-creating it
                    <button
                      className="del"
                      title={
                        e.source === "rejected"
                          ? "Rejected — click to restore as a confirmed event"
                          : "Reject: this event did not happen"
                      }
                      onClick={() =>
                        act(() =>
                          e.source === "rejected"
                            ? api.confirmEvent(e.id)
                            : api.rejectEvent(e.id),
                        )
                      }
                    >
                      {e.source === "rejected" ? "↺" : "✕"}
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}

/* ---------------- quality note ---------------- */

function QualityNote({
  cal,
  shots,
}: {
  cal: CalibrationData | null;
  shots: ShotData[];
}) {
  if (shots.length === 0) return null;
  let text: string;
  if (!cal) {
    text =
      "Clip isn't calibrated — speeds are pixel-track only. Calibrate to unlock km/h, the bounce map and placement stats.";
  } else {
    const n = shots.length;
    const fell2d = shots.filter(
      (s) => s.speed_kmh_3d == null && s.speed_kmh != null,
    ).length;
    const noSpeed = shots.filter(
      (s) => s.speed_kmh_3d == null && s.speed_kmh == null,
    ).length;
    const noSpin = shots.filter((s) => !s.spin || s.spin === "unknown").length;
    const parts = [`Clip is calibrated, so speeds are true km/h.`];
    const caveats: string[] = [];
    if (fell2d) caveats.push(`${fell2d} of ${n} shots fell back to 2D speed`);
    if (noSpeed) caveats.push(`${noSpeed} have no reliable speed`);
    if (noSpin) caveats.push(`${noSpin} spins couldn't be classified`);
    if (caveats.length)
      parts.push(`${caveats.join(", ")} — shown as em-dashes, never guessed.`);
    text = parts.join(" ");
  }
  return (
    <div className="quality-note">
      <span className="diamond">◆</span>
      <div className="text">{text}</div>
    </div>
  );
}

/* ---------------- main view ---------------- */

/* ---------------- highlights ---------------- */

function HighlightsCard({
  clipId,
  jobs,
  onJobStarted,
}: {
  clipId: string;
  jobs: Job[];
  onJobStarted: () => void;
}) {
  const [manifest, setManifest] = useState<HighlightsManifest | null>(null);
  const [error, setError] = useState<string | null>(null);
  const exportJob =
    [...jobs].reverse().find((j) => j.stage === "export_highlights") ?? null;
  const exporting =
    exportJob?.status === "pending" || exportJob?.status === "running";
  const busy = jobs.some(
    (j) => j.status === "pending" || j.status === "running" || j.status === "cancelling",
  );

  // refetch when the export job settles (or on clip switch)
  useEffect(() => {
    api
      .getHighlights(clipId)
      .then(setManifest)
      .catch(() => setManifest(null));
  }, [clipId, exporting]);

  const build = async () => {
    setError(null);
    try {
      await api.buildHighlights(clipId);
      onJobStarted();
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    }
  };

  return (
    <section className="section section-pad" data-screen-label="Highlights">
      <div className="court-head">
        <h2 className="section-title" style={{ flex: 1 }}>
          HIGHLIGHTS
        </h2>
        <button className="btn-small" onClick={build} disabled={busy}>
          {exporting
            ? `exporting… ${Math.round((exportJob?.progress ?? 0) * 100)}%`
            : manifest
              ? "re-export"
              : "export"}
        </button>
      </div>
      {error && <div className="card-error"><span className="x">✕</span>{error}</div>}
      {manifest ? (
        <div className="hl-list">
          {manifest.montage && (
            <a
              className="hl-row montage"
              href={api.highlightUrl(clipId, manifest.montage.file)}
              download
            >
              <span className="hl-name">★ Best-rallies montage</span>
              <span className="hl-meta num">
                {manifest.montage.rallies.length} rallies
              </span>
            </a>
          )}
          {manifest.rallies.map((r) => (
            <a
              key={r.index}
              className="hl-row"
              href={api.highlightUrl(clipId, r.file)}
              download
            >
              <span className="hl-name">Rally {r.index + 1}</span>
              <span className="hl-meta num">
                {r.shots} shots · {fmtSeconds(r.duration_s)}
                {r.top_speed_kmh ? ` · ${Math.round(r.top_speed_kmh)} km/h` : ""}
              </span>
            </a>
          ))}
        </div>
      ) : (
        !exporting && (
          <div className="panel-empty">
            Export cuts one MP4 per rally plus a best-rallies montage from
            the rendered video.
          </div>
        )
      )}
    </section>
  );
}

export default function AnalysisView({
  clip,
  jobs,
  onJobStarted,
}: {
  clip: Clip;
  jobs: Job[];
  onJobStarted: () => void;
}) {
  const [track, setTrack] = useState<TrackData | null>(null);
  const [events, setEvents] = useState<EventData[]>([]);
  const [shots, setShots] = useState<ShotData[]>([]);
  const [stats, setStats] = useState<ClipStats | null>(null);
  const [players, setPlayers] = useState<PlayersData | null>(null);
  const [spec, setSpec] = useState<CourtSpec | null>(null);
  const [cal, setCal] = useState<CalibrationData | null>(null);
  const [rallyCount, setRallyCount] = useState<number | null>(null);
  const [fxOk, setFxOk] = useState(false);
  // Last-Modified of render_fx.mp4: cache-buster + remount key, so a
  // re-render actually replaces the old (browser-cached) video
  const [fxVer, setFxVer] = useState("");
  const [artVer, setArtVer] = useState(0);
  const [videoTab, setVideoTab] = useState<"rendered" | "original">("rendered");
  const [frame, setFrame] = useState(0);
  const [debug, setDebug] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);

  const busy = jobs.some((j) => j.status === "pending" || j.status === "running" || j.status === "cancelling");
  const settledJobs = jobs
    .filter((j) => j.status === "done" || j.status === "error" || j.status === "cancelled")
    .map((j) => `${j.id}:${j.status}`)
    .join(",");
  const running = jobs.find((j) => j.status === "running") ?? null;
  const fps = track?.fps ?? clip.fps ?? 30;
  const total = clip.frame_count ?? track?.points.length ?? 1;

  const reload = useCallback(() => {
    api.getTrack(clip.id).then(setTrack);
    api.listEvents(clip.id).then(setEvents);
    api.listShots(clip.id).then(setShots);
    api.getStats(clip.id).then(setStats).catch(() => setStats(null));
    api.getPlayers(clip.id).then(setPlayers).catch(() => setPlayers(null));
    api
      .getScore(clip.id)
      .then((s) => setRallyCount(s.rallies.length))
      .catch(() => setRallyCount(null));
  }, [clip.id]);

  useEffect(() => {
    api.getCalibration(clip.id).then((c) => {
      setCal(c);
      api.courtSpec(c?.sport ?? "padel").then(setSpec);
    });
  }, [clip.id]);

  useEffect(() => {
    reload();
    if (!busy) {
      // artifact files (heatmaps etc.) may have been rewritten — bump the
      // cache-buster their URLs carry
      setArtVer((v) => v + 1);
    }
  }, [busy, settledJobs, reload]);

  useEffect(() => {
    // Always bypass HTTP cache on the probe so re-rendered videos never inherit
    // a heuristically-cached ETag / Last-Modified from an older render.
    let alive = true;
    const ctrl = new AbortController();
    fetch(api.fxVideoUrl(clip.id), {
      method: "HEAD",
      cache: "no-store",
      signal: ctrl.signal,
    })
      .then((r) => {
        if (alive) {
          setFxOk(r.ok);
          setFxVer(
            r.ok
              ? (r.headers.get("etag") ?? r.headers.get("last-modified") ?? "")
              : "",
          );
        }
      })
      .catch(() => {
        if (alive) {
          setFxOk(false);
          setFxVer("");
        }
      });
    return () => {
      alive = false;
      ctrl.abort();
    };
  }, [clip.id, busy, artVer]);

  useEffect(() => {
    // timeupdate fires ~4x/s — too coarse for the live minimap dots and the
    // scrubber playhead, so sample currentTime every animation frame while
    // playing (same-value setFrame calls bail out without re-rendering)
    let raf = 0;
    const tick = () => {
      const v = videoRef.current;
      if (v && !v.paused && !v.ended)
        setFrame(Math.min(total - 1, Math.round(v.currentTime * fps)));
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [fps, total]);

  const seek = useCallback(
    (f: number) => {
      const cf = Math.max(0, Math.min(f, total - 1));
      setFrame(cf);
      const v = videoRef.current;
      if (v) v.currentTime = cf / fps + 1e-4;
    },
    [fps, total],
  );

  const act = async (fn: () => Promise<unknown>) => {
    setError(null);
    try {
      await fn();
      onJobStarted();
    } catch (e) {
      setError(String(e));
    }
  };

  const selShot = useMemo(
    () => shots.findIndex((s) => Math.abs(s.hit_frame - frame) <= 2),
    [shots, frame],
  );

  const raw = track?.raw_detections[frame] ?? null;
  const smooth = track?.points[frame] ?? null;
  const tail = useMemo(() => {
    if (!track) return [];
    const pts: [number, number][] = [];
    for (let f = Math.max(0, frame - 12); f <= frame; f++) {
      const p = track.points[f];
      if (p) pts.push(p);
    }
    return pts;
  }, [track, frame]);

  return (
    <div className="analysis-grid" data-screen-label="Analysis">
      <div className="left-col">
        {/* ============ VIDEO ZONE ============ */}
        <section className="section video-zone" data-screen-label="Video zone">
          <div className="video-frame">
            {debug && track && clip.width && clip.height ? (
              <>
                <svg
                  viewBox={`0 0 ${clip.width} ${clip.height}`}
                  className="debug-svg"
                >
                  <image
                    href={api.frameUrl(clip.id, frame / fps)}
                    width={clip.width}
                    height={clip.height}
                  />
                  {tail.length > 1 && (
                    <polyline
                      points={tail.map(([x, y]) => `${x},${y}`).join(" ")}
                      className="debug-tail"
                    />
                  )}
                  {raw && <circle cx={raw[0]} cy={raw[1]} r={10} className="debug-raw" />}
                  {smooth && (
                    <circle cx={smooth[0]} cy={smooth[1]} r={6} className="debug-smooth" />
                  )}
                </svg>
                <div className="debug-legend">
                  <span>
                    <span className="dot" style={{ background: "#d4f53a" }} />
                    smoothed
                  </span>
                  <span>
                    <span
                      className="dot"
                      style={{ background: "transparent", border: "1.5px solid rgba(255,255,255,.55)" }}
                    />
                    raw{raw ? ` · conf ${raw[2].toFixed(2)}` : " · no detection"}
                  </span>
                </div>
              </>
            ) : (
              <>
                <video
                  key={`${clip.id}-${videoTab === "rendered" && fxOk}-${fxVer}`}
                  ref={videoRef}
                  src={
                    videoTab === "rendered" && fxOk
                      ? api.fxVideoUrl(clip.id, fxVer)
                      : api.videoUrl(clip.id)
                  }
                  controls
                  onLoadedMetadata={(e) => {
                    // keep the playhead when switching original <-> rendered
                    e.currentTarget.currentTime = frame / fps + 1e-4;
                  }}
                  onTimeUpdate={(e) =>
                    setFrame(
                      Math.min(
                        total - 1,
                        Math.round(e.currentTarget.currentTime * fps),
                      ),
                    )
                  }
                />
                {videoTab === "rendered" && !fxOk && track && !busy && (
                  <div className="video-note">
                    effects not rendered yet — showing original
                  </div>
                )}
              </>
            )}
            <div className="video-timecode num">
              {fmtTime(frame, fps)} / {fmtTime(total, fps)}
            </div>
          </div>

          {/* control bar */}
          <div className="control-bar">
            <Seg
              options={[
                {
                  value: "rendered" as const,
                  label: "Rendered",
                  disabled: !fxOk,
                  title: fxOk ? undefined : "no effects render yet",
                },
                { value: "original" as const, label: "Original" },
              ]}
              value={videoTab === "rendered" && fxOk ? "rendered" : "original"}
              onChange={setVideoTab}
            />
            <span className="frame-label num">
              frame {frame} / {total - 1}
            </span>
            <div className="spacer" />
            {busy ? (
              <span className="section-sub num">
                analyzing — {running ? `${running.stage} ${Math.round(running.progress * 100)}%` : "queued"}
              </span>
            ) : (
              <>
                {track && (
                  <Toggle
                    on={debug}
                    onToggle={() => setDebug(!debug)}
                    label="Debug detections"
                  />
                )}
                <button
                  className="btn-ghost"
                  onClick={() => act(() => api.analyze(clip.id))}
                >
                  {track ? "↻ Re-run analysis" : "Analyze clip"}
                </button>
                {track && (
                  <button
                    className="btn-ghost"
                    onClick={() => {
                      setDirty(false);
                      act(() => api.rerender(clip.id));
                    }}
                  >
                    ✦ Re-render effects
                  </button>
                )}
                {fxOk && (
                  <a
                    className="btn-accent"
                    href={api.fxVideoUrl(clip.id, fxVer)}
                    download={`${clip.original_name.replace(/\.[^.]+$/, "")}_fx.mp4`}
                  >
                    ↓ DOWNLOAD MP4
                  </a>
                )}
              </>
            )}
          </div>
          {error && (
            <p className="error-text" style={{ padding: "0 16px 12px", margin: 0 }}>
              {error}
            </p>
          )}

          {/* scrubber */}
          {track && (
            <div className="scrub-outer">
              <div
                className="scrub-bar"
                onClick={(e) => {
                  const r = e.currentTarget.getBoundingClientRect();
                  seek(Math.round(((e.clientX - r.left) / r.width) * (total - 1)));
                }}
              >
                {events.map((ev) => (
                  <span
                    key={ev.id}
                    className={`scrub-tick ${ev.type}`}
                    style={{ left: `${(100 * ev.frame) / Math.max(total - 1, 1)}%` }}
                    title={`${ev.type.replace("_", " ")} @ f${ev.frame}`}
                  />
                ))}
                <div
                  className="scrub-playhead"
                  style={{ left: `${(100 * frame) / Math.max(total - 1, 1)}%` }}
                />
              </div>
              <div className="scrub-legend-row">
                <span className="legend">
                  <span className="sq" style={{ background: "#5aa9ff" }} />
                  hit
                </span>
                <span className="legend">
                  <span className="sq" style={{ background: "#ffd84d" }} />
                  floor bounce
                </span>
                <span className="legend">
                  <span className="sq" style={{ background: "#ff9838" }} />
                  wall bounce
                </span>
                <div className="spacer" />
                <span className="legend num">0:00 – {fmtTime(total, fps)}</span>
              </div>
            </div>
          )}
        </section>

        {/* ============ SCORE & RALLIES ============ */}
        <ScoreRallies refresh={artVer} clipId={clip.id} fps={fps} onSeek={seek} />

        {/* ============ SHOT TABLE ============ */}
        <section className="section" data-screen-label="Shot table">
          <div style={{ display: "flex", alignItems: "baseline", gap: 12, padding: "18px 20px 12px" }}>
            <h2 className="section-title">SHOTS</h2>
            <span className="section-sub num">
              {shots.length} hit{shots.length === 1 ? "" : "s"} · click a row to seek
            </span>
          </div>
          {shots.length === 0 ? (
            <div className="panel-empty">No shots yet — run analysis first.</div>
          ) : (
            <div className="shot-table-wrap">
              <div className="shot-table">
                <div className="shot-grid shot-head">
                  <div className="col-head">#</div>
                  <div className="col-head">SERVE</div>
                  <div className="col-head">PLAYER</div>
                  <div className="col-head">STROKE</div>
                  <div className="col-head" style={{ textAlign: "right" }}>
                    SPEED
                  </div>
                  <div className="col-head">SPIN</div>
                  <div className="col-head" style={{ textAlign: "right" }}>
                    NET CLEAR
                  </div>
                  <div className="col-head">CONF</div>
                </div>
                <div className="shot-rows">
                  {shots.map((s, i) => (
                    <ShotRow
                      key={s.id}
                      shot={s}
                      idx={i}
                      selected={i === selShot}
                      onPick={() => seek(s.hit_frame)}
                    />
                  ))}
                </div>
              </div>
            </div>
          )}
        </section>

        {/* ============ REVIEW QUEUE ============ */}
        {track && (
          <ReviewQueue
            clipId={clip.id}
            fps={fps}
            reloadKey={artVer}
            onSeek={seek}
            onReviewed={() => {
              setDirty(false);
              onJobStarted();
              reload();
              setArtVer((v) => v + 1);
            }}
          />
        )}

        {/* ============ EVENT EDITOR ============ */}
        {track && (
          <EventEditor
            clipId={clip.id}
            events={events}
            frame={frame}
            fps={fps}
            dirty={dirty}
            onEdited={(seekTo) => {
              if (seekTo != null) {
                seek(seekTo);
              } else {
                setDirty(false);
                onJobStarted();
                reload();
                setArtVer((v) => v + 1);
              }
            }}
          />
        )}
      </div>

      {/* ============ RIGHT RAIL ============ */}
      <div className="rail" data-screen-label="Insight rail">
        <MatchStats stats={stats} shots={shots} rallyCount={rallyCount} />
        <CourtCard
          clipId={clip.id}
          spec={spec}
          cal={cal}
          events={events}
          stats={stats}
          players={players}
          currentFrame={frame}
          refresh={artVer}
        />
        <HighlightsCard clipId={clip.id} jobs={jobs} onJobStarted={onJobStarted} />
        <TrajectoryComparison clipId={clip.id} jobs={jobs} onJobStarted={onJobStarted} onSeek={seek} />
        <QualityNote cal={cal} shots={shots} />
      </div>
    </div>
  );
}
