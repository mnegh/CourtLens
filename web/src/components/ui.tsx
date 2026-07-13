/** Shared bits for the CourtLens design system. */

export const NEAR_COLOR = "#3ecf6e";
export const FAR_COLOR = "#5a8dee";

/** Per-identity colors/tags — hues stay green-ish (near) and blue-ish
 * (far) so side reads at a glance; must match effects/pose_overlay.py. */
export const PLAYER_COLORS: Record<string, string> = {
  near_a: "#3ecf6e",
  near_b: "#3ecfcf",
  far_a: "#5a8dee",
  far_b: "#c98bff",
};
export const PLAYER_TAGS: Record<string, string> = {
  near_a: "N1",
  near_b: "N2",
  far_a: "F1",
  far_b: "F2",
};

/** Confidence displayed as a quiet tier pill, never a raw percentage. */
export function confTier(c: number | null | undefined): {
  label: string;
  dot: string;
} {
  if (c == null) return { label: "—", dot: "#3a3e33" };
  if (c >= 0.8) return { label: "high", dot: "#9ba88a" };
  if (c >= 0.6) return { label: "med", dot: "#6b7062" };
  return { label: "low", dot: "#4a4e42" };
}

/** frame -> "m:ss" */
export function fmtTime(frame: number, fps: number): string {
  const t = frame / Math.max(fps, 1);
  const m = Math.floor(t / 60);
  const s = Math.floor(t % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

export function fmtSeconds(secs: number): string {
  const m = Math.floor(secs / 60);
  const s = Math.round(secs % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

export function Toggle({
  on,
  onToggle,
  label,
  small = false,
}: {
  on: boolean;
  onToggle: () => void;
  label: string;
  small?: boolean;
}) {
  return (
    <label className={small ? "toggle small" : "toggle"} onClick={onToggle}>
      <span className={small ? "t-label small" : "t-label"}>{label}</span>
      <span className={on ? "track on" : "track"}>
        <span className="knob" />
      </span>
    </label>
  );
}

export function Seg<T extends string>({
  options,
  value,
  onChange,
}: {
  options: { value: T; label: string; disabled?: boolean; title?: string }[];
  value: T;
  onChange: (v: T) => void;
}) {
  return (
    <div className="seg">
      {options.map((o) => (
        <button
          key={o.value}
          className={o.value === value ? "active" : ""}
          disabled={o.disabled}
          title={o.title}
          onClick={() => onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}
