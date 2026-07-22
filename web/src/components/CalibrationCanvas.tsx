import { useEffect, useMemo, useRef, useState } from "react";
import { api, CalibrationData, CalibrationSource, Clip, CourtSpec } from "../api";
import Minimap from "./Minimap";

type Points = Record<string, [number, number]>;

const MIN_GROUND = 4;
const POSE_MIN = 6;

const LOUPE = 180; // loupe box size, css px
const ZOOM = 4; // magnification relative to the displayed canvas

interface Hover {
  u: number; // video coords
  v: number;
  cx: number; // css px within the canvas
  cy: number;
  scale: number; // video px per css px
  boxW: number; // canvas css size, for loupe edge-flipping
  boxH: number;
}

export default function CalibrationCanvas({
  clip,
  onCalibrated,
}: {
  clip: Clip;
  onCalibrated?: (cal: CalibrationData) => void;
}) {
  const [sport, setSport] = useState<string>("padel");
  const [refine, setRefine] = useState(true);
  const [spec, setSpec] = useState<CourtSpec | null>(null);
  const [points, setPoints] = useState<Points>({});
  const [targetId, setTargetId] = useState<string | null>(null);
  const [skipped, setSkipped] = useState<Set<string>>(new Set());
  const [result, setResult] = useState<CalibrationData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [hover, setHover] = useState<Hover | null>(null);
  const [sources, setSources] = useState<CalibrationSource[]>([]);
  const [copyFrom, setCopyFrom] = useState<string>("");
  // frame used for clicking (seconds) — clips that open on a splash
  // screen calibrate from a later frame; the mount is fixed, so already
  // placed points stay valid when the frame changes
  const [frameT, setFrameT] = useState(0);
  const dragging = useRef<string | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    api
      .listCalibrations()
      .then((cs) => setSources(cs.filter((c) => c.clip_id !== clip.id)))
      .catch(() => setSources([]));
  }, [clip.id]);

  useEffect(() => {
    api.getCalibration(clip.id).then((cal) => {
      if (cal) {
        setSport(cal.sport);
        setPoints(cal.points);
        setResult(cal);
      }
    });
  }, [clip.id]);

  useEffect(() => {
    api.courtSpec(sport).then(setSpec);
  }, [sport]);

  // First unplaced keypoint in priority order = suggested next target
  const nextId = useMemo(() => {
    if (!spec) return null;
    const un = spec.keypoints.filter((k) => !(k.id in points) && !skipped.has(k.id));
    return un.length ? un[0].id : null;
  }, [spec, points, skipped]);
  const activeId = targetId ?? nextId;

  const groundCount = useMemo(() => {
    if (!spec) return 0;
    return Object.keys(points).filter(
      (id) => spec.keypoints.find((k) => k.id === id)?.xyz[2] === 0,
    ).length;
  }, [spec, points]);

  if (!spec || !clip.width || !clip.height) return <p>Loading…</p>;

  const toVideoCoords = (e: React.PointerEvent): [number, number] => {
    const r = svgRef.current!.getBoundingClientRect();
    return [
      ((e.clientX - r.left) / r.width) * clip.width!,
      ((e.clientY - r.top) / r.height) * clip.height!,
    ];
  };

  const trackHover = (e: React.PointerEvent) => {
    const r = svgRef.current!.getBoundingClientRect();
    const cx = e.clientX - r.left;
    const cy = e.clientY - r.top;
    setHover({
      u: (cx / r.width) * clip.width!,
      v: (cy / r.height) * clip.height!,
      cx,
      cy,
      scale: clip.width! / r.width,
      boxW: r.width,
      boxH: r.height,
    });
  };

  const placePoint = (e: React.PointerEvent) => {
    if (dragging.current || !activeId) return;
    const [u, v] = toVideoCoords(e);
    setPoints((p) => ({ ...p, [activeId]: [u, v] }));
    setTargetId(null);
    setResult(null);
  };

  const submit = async () => {
    setBusy(true);
    setError(null);
    try {
      const cal = await api.createCalibration(
        clip.id, sport, points, refine, frameT,
      );
      setResult(cal);
      setPoints(cal.points); // may be snapped/normalized by the server
      onCalibrated?.(cal);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  const activeKp = spec.keypoints.find((k) => k.id === activeId);

  return (
    <div className="calib-layout">
      <div className="calib-canvas">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${clip.width} ${clip.height}`}
          onPointerDown={placePoint}
          onPointerMove={(e) => {
            trackHover(e);
            if (!dragging.current) return;
            const [u, v] = toVideoCoords(e);
            setPoints((p) => ({ ...p, [dragging.current!]: [u, v] }));
            setResult(null);
          }}
          onPointerUp={() => (dragging.current = null)}
          onPointerLeave={() => {
            dragging.current = null;
            setHover(null);
          }}
        >
          <image
            href={api.frameUrl(clip.id, frameT)}
            width={clip.width}
            height={clip.height}
          />
          {result?.overlay_lines.map((l, i) => (
            <polyline
              key={i}
              points={l.points.map(([u, v]) => `${u},${v}`).join(" ")}
              className={l.elevated ? "overlay-line elevated" : "overlay-line"}
            />
          ))}
          {Object.entries(points).map(([id, [u, v]]) => (
            <g
              key={id}
              className="calib-point"
              onPointerDown={(e) => {
                e.stopPropagation();
                dragging.current = id;
                setTargetId(id);
              }}
            >
              <circle cx={u} cy={v} r={clip.width! / 180} />
              <text x={u + clip.width! / 150} y={v - clip.width! / 250}>
                {id}
                {result?.point_errors_px?.[id] !== undefined &&
                  ` (${result.point_errors_px[id].toFixed(1)}px)`}
              </text>
            </g>
          ))}
        </svg>
        {hover &&
          (() => {
            // magnified square around the cursor, flipped away from edges
            const region = (LOUPE / ZOOM) * hover.scale; // video px shown
            const gap = region * 0.05; // crosshair opening at the center
            const left =
              hover.cx + 18 + LOUPE > hover.boxW
                ? hover.cx - 18 - LOUPE
                : hover.cx + 18;
            const top =
              hover.cy - 18 - LOUPE < 0 ? hover.cy + 18 : hover.cy - 18 - LOUPE;
            return (
              <div
                className="calib-loupe"
                style={{ left, top, width: LOUPE, height: LOUPE }}
              >
                <svg
                  viewBox={`${hover.u - region / 2} ${hover.v - region / 2} ${region} ${region}`}
                >
                  <image
                    href={api.frameUrl(clip.id, frameT)}
                    width={clip.width}
                    height={clip.height}
                  />
                  {result?.overlay_lines.map((l, i) => (
                    <polyline
                      key={i}
                      points={l.points.map(([u, v]) => `${u},${v}`).join(" ")}
                      className={
                        l.elevated ? "overlay-line elevated" : "overlay-line"
                      }
                    />
                  ))}
                  {Object.entries(points).map(([id, [u, v]]) => (
                    <circle
                      key={id}
                      cx={u}
                      cy={v}
                      r={region / 26}
                      className="loupe-point"
                    />
                  ))}
                  <g className="loupe-cross">
                    <line x1={hover.u - region / 2} y1={hover.v} x2={hover.u - gap} y2={hover.v} />
                    <line x1={hover.u + gap} y1={hover.v} x2={hover.u + region / 2} y2={hover.v} />
                    <line x1={hover.u} y1={hover.v - region / 2} x2={hover.u} y2={hover.v - gap} />
                    <line x1={hover.u} y1={hover.v + gap} x2={hover.u} y2={hover.v + region / 2} />
                  </g>
                </svg>
                <span className="loupe-zoom num">{ZOOM}×</span>
              </div>
            );
          })()}
      </div>

      <aside className="calib-sidebar">
        <h3>Calibration</h3>
        <label className="clip-details">
          sport:{" "}
          <select
            value={sport}
            onChange={(e) => {
              setSport(e.target.value);
              setPoints({});
              setResult(null);
              setTargetId(null);
              setSkipped(new Set());
            }}
          >
            <option value="padel">padel</option>
            <option value="tennis">tennis</option>
          </select>
        </label>
        <label className="clip-details">
          frame:{" "}
          <input
            type="range"
            min={0}
            max={Math.max(Math.floor(clip.duration_s ?? 0) - 1, 0)}
            step={1}
            value={frameT}
            onChange={(e) => setFrameT(Number(e.target.value))}
          />{" "}
          <input
            type="number"
            min={0}
            max={Math.max(Math.floor(clip.duration_s ?? 0) - 1, 0)}
            value={frameT}
            onChange={(e) => setFrameT(Math.max(0, Number(e.target.value)))}
            style={{ width: "4.5em" }}
          />
          s
        </label>
        {activeKp ? (
          <div className="calib-guide">
            <p>
              Click: <strong>{activeKp.label}</strong>
            </p>
            <Minimap spec={spec} highlightKeypoint={activeKp.id} />
            <button
              onClick={() => {
                setSkipped((s) => new Set(s).add(activeKp.id));
                setTargetId(null);
              }}
            >
              Skip this point
            </button>
          </div>
        ) : (
          <p>All keypoints placed.</p>
        )}

        <p className="calib-status">
          {Object.keys(points).length} placed ({groundCount} ground).{" "}
          {groundCount < MIN_GROUND
            ? `Need ≥${MIN_GROUND} ground points.`
            : Object.keys(points).length < POSE_MIN
              ? "Enough for a flat map; add elevated points (net posts, glass tops) for full 3D."
              : "Enough for full 3D pose."}
        </p>

        <label className="clip-details">
          <input
            type="checkbox"
            checked={refine}
            onChange={(e) => setRefine(e.target.checked)}
          />{" "}
          snap clicks to line intersections
        </label>
        {sources.length > 0 && (
          <div className="calib-copy">
            <select
              value={copyFrom}
              onChange={(e) => setCopyFrom(e.target.value)}
            >
              <option value="">Same camera as…</option>
              {sources.map((c) => (
                <option key={c.clip_id} value={c.clip_id}>
                  {c.name} ({c.sport}
                  {c.has_pose ? ", 3D" : ""})
                </option>
              ))}
            </select>
            <button
              disabled={!copyFrom || busy}
              onClick={async () => {
                setBusy(true);
                setError(null);
                try {
                  const cal = await api.copyCalibration(clip.id, copyFrom, refine);
                  setSport(cal.sport);
                  setResult(cal);
                  setPoints(cal.points);
                  onCalibrated?.(cal);
                } catch (e) {
                  setError(String(e));
                } finally {
                  setBusy(false);
                }
              }}
            >
              Copy calibration
            </button>
          </div>
        )}
        <div className="calib-actions">
          {(
            <button
              disabled={busy}
              onClick={async () => {
                setBusy(true);
                setError(null);
                try {
                  const cal = await api.autoCalibration(clip.id, sport, frameT);
                  setResult(cal);
                  setPoints(cal.points);
                  onCalibrated?.(cal);
                } catch (e) {
                  setError(String(e));
                } finally {
                  setBusy(false);
                }
              }}
            >
              ✨ Auto-detect
            </button>
          )}
          <button
            onClick={() => {
              setPoints({});
              setResult(null);
              setTargetId(null);
              setSkipped(new Set());
            }}
          >
            Reset
          </button>
          <button
            disabled={groundCount < MIN_GROUND || busy}
            onClick={submit}
            className="primary"
          >
            {busy ? "Computing…" : "Compute calibration"}
          </button>
        </div>

        {error && <p className="calib-error">{error}</p>}
        {result && (
          <div className="calib-result">
            <p>
              ✓ Calibrated.{" "}
              {result.camera_position
                ? `Full 3D pose — camera at (${result.camera_position
                    .map((x) => x.toFixed(1))
                    .join(", ")}) m, reprojection ${result.pose_reproj_error_px?.toFixed(
                    2,
                  )} px.`
                : "Ground homography only (no 3D pose — add elevated points)."}
            </p>
            <p>
              Check the green lines against the real court lines; drag any point
              to refine, then recompute.
            </p>
          </div>
        )}
      </aside>
    </div>
  );
}
