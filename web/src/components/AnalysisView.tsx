import { useCallback, useEffect, useMemo, useState } from "react";
import {
  api,
  CalibrationData,
  Clip,
  ClipStats,
  CourtSpec,
  EventData,
  Job,
  ShotData,
  SpeedSummary,
  TrackData,
} from "../api";
import Minimap, { bounceStatus } from "./Minimap";

const TYPE_LABEL: Record<string, string> = {
  hit: "Hit",
  floor_bounce: "Floor bounce",
  wall_bounce: "Wall bounce",
};
const TYPE_COLOR: Record<string, string> = {
  hit: "#4fc3ff",
  floor_bounce: "#ffd23f",
  wall_bounce: "#ff8c5a",
};

/** Analysis tab: run the pipeline, review FX render, edit events, see shots. */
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
  const [spec, setSpec] = useState<CourtSpec | null>(null);
  const [cal, setCal] = useState<CalibrationData | null>(null);
  const [showCoverage, setShowCoverage] = useState(false);
  const [frameIdx, setFrameIdx] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const busy = jobs.some((j) => j.status === "pending" || j.status === "running");
  const fxDone = jobs.some((j) => j.stage === "render_fx" && j.status === "done");

  const reload = useCallback(() => {
    api.getTrack(clip.id).then(setTrack);
    api.listEvents(clip.id).then(setEvents);
    api.listShots(clip.id).then(setShots);
    api.getStats(clip.id).then(setStats).catch(() => setStats(null));
  }, [clip.id]);

  useEffect(() => {
    api.getCalibration(clip.id).then((c) => {
      setCal(c);
      api.courtSpec(c?.sport ?? "padel").then(setSpec);
    });
  }, [clip.id]);
  useEffect(() => {
    if (!busy) reload();
  }, [busy, reload]);

  const act = async (fn: () => Promise<unknown>, refreshJobs = false) => {
    setError(null);
    try {
      await fn();
      if (refreshJobs) onJobStarted();
      else reload();
    } catch (e) {
      setError(String(e));
    }
  };

  const bounces = useMemo(
    () => events.filter((e) => e.type === "floor_bounce" && e.court_x != null),
    [events],
  );

  return (
    <div>
      {!busy && (
        <div className="calib-actions" style={{ marginBottom: 12 }}>
          <button className="primary" onClick={() => act(() => api.analyze(clip.id), true)}>
            {track ? "Re-run analysis" : "Analyze (ball tracking)"}
          </button>
          {track && (
            <button onClick={() => act(() => api.rerender(clip.id), true)}>
              Re-render effects
            </button>
          )}
        </div>
      )}
      {error && <p className="calib-error">{error}</p>}

      {fxDone && (
        <>
          <video src={api.fxVideoUrl(clip.id)} controls className="player" />
          <p>
            <a className="linkish" href={api.fxVideoUrl(clip.id)} download={`${clip.original_name.replace(/\.[^.]+$/, "")}_fx.mp4`}>
              ⬇ Download annotated video
            </a>
          </p>
        </>
      )}

      {stats && <StatsCards stats={stats} />}

      {shots.length > 0 && (
        <>
          <h3>Shots</h3>
          <table className="shots-table">
            <thead>
              <tr>
                <th>#</th><th>Frame</th><th>Player</th><th>Stroke</th>
                <th>Speed</th><th>Speed (3D fit)</th><th>Spin</th>
                <th>Net clear</th><th>Confidence</th>
              </tr>
            </thead>
            <tbody>
              {shots.map((s, i) => (
                <tr key={s.id} onClick={() => setFrameIdx(s.hit_frame)}>
                  <td>{i + 1}{s.is_serve ? " 🎾" : ""}</td>
                  <td>{s.hit_frame}</td>
                  <td>{s.player ?? "–"}</td>
                  <td>
                    {s.stroke && s.stroke !== "unknown"
                      ? `${s.stroke}${s.stroke_confidence != null ? ` (${Math.round(s.stroke_confidence * 100)}%)` : ""}`
                      : "–"}
                  </td>
                  <td>
                    {s.speed_kmh != null
                      ? `${s.speed_kmh.toFixed(0)} km/h`
                      : s.speed_px_s != null
                        ? `${s.speed_px_s.toFixed(0)} px/s`
                        : "–"}
                  </td>
                  <td>{s.speed_kmh_3d != null ? `${s.speed_kmh_3d.toFixed(0)} km/h` : "–"}</td>
                  <td>
                    {s.spin && s.spin !== "unknown"
                      ? `${s.spin}${s.spin_confidence != null ? ` (${Math.round(s.spin_confidence * 100)}%)` : ""}`
                      : "–"}
                  </td>
                  <td>{s.net_clearance_m != null ? `${(s.net_clearance_m * 100).toFixed(0)} cm` : "–"}</td>
                  <td>{(s.confidence * 100).toFixed(0)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="clip-details">🎾 = serve (first hit of a rally)</p>
        </>
      )}

      {track && (
        <div className="analysis-grid">
          <div>
            <h3>Track & events</h3>
            <Scrubber
              clip={clip}
              track={track}
              events={events}
              frameIdx={frameIdx}
              setFrameIdx={setFrameIdx}
            />
            <div className="event-add">
              add event at frame {frameIdx}:{" "}
              {Object.entries(TYPE_LABEL).map(([t, label]) => (
                <button key={t} onClick={() => act(() => api.createEvent(clip.id, frameIdx, t))}>
                  + {label}
                </button>
              ))}
            </div>
            <ul className="event-list">
              {events.map((ev) => (
                <li key={ev.id} className={ev.frame === frameIdx ? "current" : ""}>
                  <span
                    className="event-dot"
                    style={{ background: TYPE_COLOR[ev.type] }}
                  />
                  <button className="linkish" onClick={() => setFrameIdx(ev.frame)}>
                    f{ev.frame}
                  </button>
                  <select
                    value={ev.type}
                    onChange={(e) => act(() => api.updateEvent(ev.id, { type: e.target.value }))}
                  >
                    {Object.entries(TYPE_LABEL).map(([t, label]) => (
                      <option key={t} value={t}>{label}</option>
                    ))}
                  </select>
                  <span className="clip-details">
                    {(ev.confidence * 100).toFixed(0)}%
                    {ev.source === "manual" ? " ✎" : ""}
                  </span>
                  <button className="delete" onClick={() => act(() => api.deleteEvent(ev.id))}>
                    ✕
                  </button>
                </li>
              ))}
            </ul>
          </div>
          <div>
            <h3>Bounce map</h3>
            {spec && (
              <div className="bounce-map">
                <Minimap spec={spec}>
                  {showCoverage && cal?.visible_court && cal.visible_court.length >= 3 && (
                    <path
                      className="blind-zone"
                      fillRule="evenodd"
                      d={`M-1,-1 H${spec.width + 1} V${spec.length + 1} H-1 Z M${cal.visible_court
                        .map(([x, y]) => `${x},${y}`)
                        .join(" L")} Z`}
                    />
                  )}
                  {bounces.map((b) => {
                    const status = bounceStatus(spec, b.court_x!, b.court_y!);
                    return (
                      <circle
                        key={b.id}
                        cx={b.court_x!}
                        cy={b.court_y!}
                        r={status === "out" ? 0.32 : 0.25}
                        className={`bounce-dot bounce-${status}`}
                        opacity={b.frame === frameIdx ? 1 : 0.75}
                      >
                        <title>{`f${b.frame} — ${status.toUpperCase()}`}</title>
                      </circle>
                    );
                  })}
                </Minimap>
                {spec.sport === "tennis" && bounces.length > 0 && (
                  <p className="clip-details minimap-legend">
                    <span className="dot in" /> in&nbsp;&nbsp;
                    <span className="dot alley" /> alley (out in singles)&nbsp;&nbsp;
                    <span className="dot out" /> out
                  </p>
                )}
                {cal?.visible_court && (
                  <label className="clip-details dev-toggle">
                    <input
                      type="checkbox"
                      checked={showCoverage}
                      onChange={(e) => setShowCoverage(e.target.checked)}
                    />{" "}
                    camera coverage (dev)
                  </label>
                )}
              </div>
            )}
            {bounces.length === 0 && (
              <p className="clip-details">
                No located bounces yet — calibrate the clip to map bounces.
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

function card(title: string, s: SpeedSummary | undefined, extra?: string) {
  if (!s || s.count === 0) return null;
  return (
    <div className="stat-card" key={title}>
      <div className="stat-title">{title}</div>
      <div className="stat-big">
        {s.max_kmh_3d ?? s.max_kmh ?? "–"}
        <span className="stat-unit"> km/h max</span>
      </div>
      <div className="clip-details">
        {s.count} shots{s.avg_kmh_3d ?? s.avg_kmh ? ` · avg ${s.avg_kmh_3d ?? s.avg_kmh} km/h` : ""}
        {s.avg_net_clearance_m != null
          ? ` · net +${(s.avg_net_clearance_m * 100).toFixed(0)} cm`
          : ""}
        {extra ? ` · ${extra}` : ""}
      </div>
    </div>
  );
}

function StatsCards({ stats }: { stats: ClipStats }) {
  const zones = Object.entries(stats.bounce_zones).sort((a, b) => b[1] - a[1]);
  const calls = stats.line_calls;
  return (
    <div className="stats-row">
      {card("All shots", stats.shots)}
      {card("Serves", stats.serves)}
      {card("Near player", stats.by_player.near)}
      {card("Far player", stats.by_player.far)}
      {stats.movement && (
        <div className="stat-card">
          <div className="stat-title">Movement</div>
          <div className="stat-big">
            {stats.movement.near?.distance_m ?? 0}
            <span className="stat-unit"> m near</span>
          </div>
          <div className="clip-details">
            far {stats.movement.far?.distance_m ?? 0} m
          </div>
        </div>
      )}
      {(zones.length > 0 || calls) && (
        <div className="stat-card">
          <div className="stat-title">Placement</div>
          <div className="clip-details">
            {zones.slice(0, 3).map(([z, n]) => (
              <div key={z}>{z}: {n}</div>
            ))}
            {calls && (
              <div>
                in {calls.in} · alley {calls.alley} · out {calls.out}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

function Scrubber({
  clip,
  track,
  events,
  frameIdx,
  setFrameIdx,
}: {
  clip: Clip;
  track: TrackData;
  events: EventData[];
  frameIdx: number;
  setFrameIdx: (v: number) => void;
}) {
  const n = track.points.length;
  const t = frameIdx / track.fps;
  const raw = track.raw_detections[frameIdx];
  const smooth = track.points[frameIdx];
  const tail = [];
  for (let f = Math.max(0, frameIdx - 12); f <= frameIdx; f++) {
    const p = track.points[f];
    if (p) tail.push(p);
  }
  return (
    <div className="debug-scrub">
      <div className="scrub-wrap">
        <input
          type="range"
          min={0}
          max={n - 1}
          value={frameIdx}
          onChange={(e) => setFrameIdx(Number(e.target.value))}
        />
        <div className="event-ticks">
          {events.map((ev) => (
            <span
              key={ev.id}
              className="tick"
              style={{
                left: `${(100 * ev.frame) / Math.max(n - 1, 1)}%`,
                background: TYPE_COLOR[ev.type],
              }}
              title={`${TYPE_LABEL[ev.type]} @ f${ev.frame}`}
              onClick={() => setFrameIdx(ev.frame)}
            />
          ))}
        </div>
      </div>
      <span className="clip-details">
        frame {frameIdx} / {n - 1} ({t.toFixed(2)}s){" "}
        {raw ? `· raw conf ${raw[2].toFixed(2)}` : "· no detection"}
      </span>
      <svg viewBox={`0 0 ${clip.width} ${clip.height}`} className="debug-frame">
        <image href={api.frameUrl(clip.id, t)} width={clip.width!} height={clip.height!} />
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
    </div>
  );
}
