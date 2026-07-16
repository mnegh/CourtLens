import { useEffect, useMemo, useState } from "react";
import {
  api,
  CalibrationData,
  ClipStats,
  CourtSpec,
  EventData,
  PlayersData,
} from "../api";
import Minimap, { bounceStatus, MINIMAP_PAD } from "./Minimap";
import {
  FAR_COLOR,
  NEAR_COLOR,
  PLAYER_COLORS,
  PLAYER_TAGS,
  Toggle,
} from "./ui";

/** Right-rail court card: bounce map / footwork heatmap tabs. */
export default function CourtCard({
  clipId,
  spec,
  cal,
  events,
  stats,
  players,
  currentFrame,
  refresh = 0,
}: {
  clipId: string;
  spec: CourtSpec | null;
  cal: CalibrationData | null;
  events: EventData[];
  stats: ClipStats | null;
  players: PlayersData | null;
  currentFrame: number;
  refresh?: number;
}) {
  const [tab, setTab] = useState<"bounces" | "heat">("bounces");
  const [blind, setBlind] = useState(true);
  const [heatOk, setHeatOk] = useState(true);
  const [heatWho, setHeatWho] = useState<string>("all");
  const [flip, setFlip] = useState(
    () => localStorage.getItem("courtlens.minimap.flip") === "1",
  );
  const toggleFlip = () =>
    setFlip((f) => {
      localStorage.setItem("courtlens.minimap.flip", f ? "0" : "1");
      return !f;
    });

  // a finished job may have (re)written the heatmaps — retry and refetch
  useEffect(() => setHeatOk(true), [refresh, clipId]);

  const bounces = events.filter(
    (e) => e.type === "floor_bounce" && e.court_x != null && e.court_y != null,
  );
  const hasBlind = !!(cal?.visible_court && cal.visible_court.length >= 3);
  const movement = stats?.movement;

  // Detection runs every `stride` frames — show the sample nearest the
  // playhead, but only if it's fresh (dots vanish rather than go stale).
  const sampledFrames = useMemo(
    () =>
      players
        ? Object.keys(players.frames)
            .map(Number)
            .sort((a, b) => a - b)
        : [],
    [players],
  );
  const livePlayers = useMemo(() => {
    if (!players || sampledFrames.length === 0) return null;
    let lo = 0,
      hi = sampledFrames.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (sampledFrames[mid] < currentFrame) lo = mid + 1;
      else hi = mid;
    }
    let best = sampledFrames[lo];
    if (lo > 0 && currentFrame - sampledFrames[lo - 1] < best - currentFrame)
      best = sampledFrames[lo - 1];
    if (Math.abs(best - currentFrame) > players.stride * 2) return null;
    return players.frames[String(best)];
  }, [players, sampledFrames, currentFrame]);

  return (
    <section className="section section-pad" data-screen-label="Court">
      <div className="court-head">
        <h2 className="section-title" style={{ flex: 1 }}>
          COURT
        </h2>
        <div className="seg">
          <button
            className={tab === "bounces" ? "active" : ""}
            onClick={() => setTab("bounces")}
          >
            Bounces
          </button>
          <button
            className={tab === "heat" ? "active" : ""}
            onClick={() => setTab("heat")}
          >
            Footwork
          </button>
        </div>
      </div>

      {tab === "bounces" &&
        (spec ? (
          <>
            <div className="court-svg-box">
              <Minimap spec={spec} flip={flip}>
                {/* net line (the elevated net is filtered from ground lines) */}
                <line
                  x1={0}
                  y1={spec.length / 2}
                  x2={spec.width}
                  y2={spec.length / 2}
                  className="minimap-net"
                />
                {blind && hasBlind && (
                  <path
                    className="blind-zone"
                    fillRule="evenodd"
                    d={`M${-MINIMAP_PAD},${-MINIMAP_PAD} H${spec.width + MINIMAP_PAD} V${spec.length + MINIMAP_PAD} H${-MINIMAP_PAD} Z M${cal!
                      .visible_court!.map(([x, y]) => `${x},${y}`)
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
                      r={status === "out" ? 0.3 : 0.24}
                      className={`bounce-dot bounce-${status}`}
                      opacity={b.frame === currentFrame ? 1 : 0.85}
                    >
                      <title>{`f${b.frame} — ${status.toUpperCase()}`}</title>
                    </circle>
                  );
                })}
                {livePlayers?.map((p, i) => (
                  <circle
                    key={`p${i}`}
                    cx={p.xy[0]}
                    cy={p.xy[1]}
                    r={0.42}
                    className="player-dot"
                    fill={
                      (p.pid && PLAYER_COLORS[p.pid]) ||
                      (p.xy[1] < spec.length / 2 ? NEAR_COLOR : FAR_COLOR)
                    }
                  >
                    {p.pid && <title>{PLAYER_TAGS[p.pid]}</title>}
                  </circle>
                ))}
              </Minimap>
            </div>
            <div className="court-legend-row">
              <span className="legend">
                <span className="dot" style={{ background: "#3ecf6e" }} />
                in
              </span>
              {players && (
                <span className="legend">
                  <span className="dot dot-ring" style={{ background: NEAR_COLOR }} />
                  <span className="dot dot-ring" style={{ background: FAR_COLOR, marginLeft: -3 }} />
                  players
                </span>
              )}
              {spec.sport === "tennis" && (
                <>
                  <span className="legend">
                    <span className="dot" style={{ background: "#ffb94a" }} />
                    alley (out in singles)
                  </span>
                  <span className="legend">
                    <span className="dot" style={{ background: "#ff5a5a" }} />
                    out
                  </span>
                </>
              )}
              <div className="spacer" />
              <Toggle small on={flip} onToggle={toggleFlip} label="flip view" />
              {hasBlind && (
                <Toggle
                  small
                  on={blind}
                  onToggle={() => setBlind(!blind)}
                  label="blind zones"
                />
              )}
            </div>
            <div className="court-note num">
              {bounces.length > 0
                ? `${bounces.length} floor bounce${bounces.length === 1 ? "" : "s"} mapped · camera at ${flip ? "top" : "bottom"} edge`
                : "No located bounces yet — calibrate the clip to map bounces."}
            </div>
          </>
        ) : (
          <div className="panel-empty">
            Calibrate the clip to unlock the bounce map.
          </div>
        ))}

      {tab === "heat" && (
        <>
          {heatOk ? (
            <img
              key={`${heatWho}-${refresh}`}
              className="heatmap-img"
              src={api.heatmapUrl(
                clipId,
                heatWho === "all" ? undefined : heatWho,
                refresh,
              )}
              alt="Footwork heatmap"
              onError={() => setHeatOk(false)}
            />
          ) : (
            <div className="panel-empty">
              Footwork heatmap not rendered yet — run analysis (needs player
              detection + calibration).
            </div>
          )}
          {heatOk && (
            <>
              {movement?.players && Object.keys(movement.players).length > 0 && (
                <div className="heat-players seg">
                  <button
                    className={heatWho === "all" ? "active" : ""}
                    onClick={() => setHeatWho("all")}
                  >
                    All
                  </button>
                  {Object.keys(movement.players)
                    .sort()
                    .map((pid) => (
                      <button
                        key={pid}
                        className={heatWho === pid ? "active" : ""}
                        style={{ color: PLAYER_COLORS[pid] }}
                        onClick={() => setHeatWho(pid)}
                      >
                        {PLAYER_TAGS[pid] ?? pid}
                      </button>
                    ))}
                </div>
              )}
              <div className="heat-scale">
                <span>low</span>
                <div className="ramp" />
                <span>high</span>
              </div>
              <div className="court-note num">
                {heatWho !== "all" && movement?.players?.[heatWho] ? (
                  <>
                    {PLAYER_TAGS[heatWho] ?? heatWho} ·{" "}
                    {movement.players[heatWho].distance_m} m covered · avg{" "}
                    {movement.players[heatWho].avg_speed_kmh} km/h
                  </>
                ) : (
                  <>
                    position density
                    {movement
                      ? ` · near ${movement.near?.distance_m ?? 0} m / far ${movement.far?.distance_m ?? 0} m covered`
                      : ""}
                  </>
                )}
              </div>
            </>
          )}
        </>
      )}
    </section>
  );
}
