import { CourtSpec } from "../api";

const PAD = 1; // meters of margin around the court

/** Top-down court diagram. Ground lines only (z components dropped).
 *  Optionally highlights one keypoint (used by the calibration guide);
 *  `children` lets callers add dots (bounces, ball position) in court coords. */
export default function Minimap({
  spec,
  highlightKeypoint,
  onClickPoint,
  children,
}: {
  spec: CourtSpec;
  highlightKeypoint?: string;
  onClickPoint?: (x: number, y: number) => void;
  children?: React.ReactNode;
}) {
  const kp = spec.keypoints.find((k) => k.id === highlightKeypoint);
  return (
    <svg
      className="minimap"
      viewBox={`${-PAD} ${-PAD} ${spec.width + 2 * PAD} ${spec.length + 2 * PAD}`}
      onClick={
        onClickPoint
          ? (e) => {
              const r = e.currentTarget.getBoundingClientRect();
              const x =
                -PAD + ((e.clientX - r.left) / r.width) * (spec.width + 2 * PAD);
              const y =
                -PAD + ((e.clientY - r.top) / r.height) * (spec.length + 2 * PAD);
              onClickPoint(x, y);
            }
          : undefined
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
    </svg>
  );
}
