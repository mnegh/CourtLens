import { useEffect, useMemo, useRef, useState } from "react";
import { api, CalibrationData, Clip, CourtSpec } from "../api";
import Minimap from "./Minimap";

type Points = Record<string, [number, number]>;

const MIN_GROUND = 4;
const POSE_MIN = 6;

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
  const dragging = useRef<string | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);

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
      const cal = await api.createCalibration(clip.id, sport, points, refine);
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
            if (!dragging.current) return;
            const [u, v] = toVideoCoords(e);
            setPoints((p) => ({ ...p, [dragging.current!]: [u, v] }));
            setResult(null);
          }}
          onPointerUp={() => (dragging.current = null)}
        >
          <image
            href={api.frameUrl(clip.id)}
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
        <div className="calib-actions">
          {sport === "tennis" && (
            <button
              disabled={busy}
              onClick={async () => {
                setBusy(true);
                setError(null);
                try {
                  const cal = await api.autoCalibration(clip.id, sport);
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
