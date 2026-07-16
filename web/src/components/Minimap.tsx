import { CourtSpec } from "../api";

export const MINIMAP_PAD = 2.0; // meters of out-of-court margin shown

/** Top-down court diagram with a margin so out-of-court bounces are visible.
 *  Ground lines only (z components dropped). Optionally highlights one
 *  keypoint (calibration guide); `children` render in court coordinates.
 *  Drawn with the camera side (y=0) at the BOTTOM: court coords are
 *  right-handed (x = camera's right) while screens are y-down, so rendering
 *  y downward would mirror the court left/right vs the video. `flip` shows
 *  the far-end view instead (camera side at the top, x reversed — a 180°
 *  turn, not a mirror). */
export default function Minimap({
  spec,
  pad = MINIMAP_PAD,
  flip = false,
  highlightKeypoint,
  onClickPoint,
  children,
}: {
  spec: CourtSpec;
  pad?: number;
  flip?: boolean;
  highlightKeypoint?: string;
  onClickPoint?: (x: number, y: number) => void;
  children?: React.ReactNode;
}) {
  const kp = spec.keypoints.find((k) => k.id === highlightKeypoint);
  return (
    <svg
      className="minimap"
      viewBox={`${-pad} ${-pad} ${spec.width + 2 * pad} ${spec.length + 2 * pad}`}
      onClick={
        onClickPoint
          ? (e) => {
              const r = e.currentTarget.getBoundingClientRect();
              const fx = (e.clientX - r.left) / r.width;
              const fy = (e.clientY - r.top) / r.height;
              const x = flip
                ? spec.width + pad - fx * (spec.width + 2 * pad)
                : -pad + fx * (spec.width + 2 * pad);
              const y = flip
                ? -pad + fy * (spec.length + 2 * pad)
                : spec.length + pad - fy * (spec.length + 2 * pad);
              onClickPoint(x, y);
            }
          : undefined
      }
    >
      <rect
        x={-pad}
        y={-pad}
        width={spec.width + 2 * pad}
        height={spec.length + 2 * pad}
        className="minimap-surround"
      />
      <g
        transform={
          flip
            ? `translate(${spec.width} 0) scale(-1 1)`
            : `translate(0 ${spec.length}) scale(1 -1)`
        }
      >
        <rect
          x={0}
          y={0}
          width={spec.width}
          height={spec.length}
          className="minimap-floor"
        />
        {spec.lines
          .filter(([a, b]) => a[2] === 0 && b[2] === 0)
          .map(([a, b], i) => (
            <line key={i} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} className="minimap-line" />
          ))}
        {kp && kp.xyz && (
          <circle cx={kp.xyz[0]} cy={kp.xyz[1]} r={0.45} className="minimap-highlight" />
        )}
        {children}
      </g>
    </svg>
  );
}

/** Where did a ground bounce land relative to the lines?
 *  Tennis: outside the doubles court = out; inside but beyond the singles
 *  sidelines = alley (out in singles play). Padel: walls keep everything in;
 *  slight out-of-bounds values are calibration noise. */
export function bounceStatus(
  spec: CourtSpec,
  x: number,
  y: number,
): "in" | "alley" | "out" {
  const eps = 0.05; // lines count as in
  if (spec.sport === "tennis") {
    if (x < -eps || x > spec.width + eps || y < -eps || y > spec.length + eps)
      return "out";
    const alley = 1.372;
    if (x < alley - eps || x > spec.width - alley + eps) return "alley";
    return "in";
  }
  return "in";
}
