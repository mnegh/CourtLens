import { useEffect, useMemo, useState } from "react";
import { api, Clip, Job, TrackData } from "../api";

/** Analysis tab: run the pipeline, watch the trail render, debug the track. */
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
  const [frameIdx, setFrameIdx] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const busy = jobs.some((j) => j.status === "pending" || j.status === "running");
  const trailDone = jobs.some(
    (j) => j.stage === "render_trail" && j.status === "done",
  );

  useEffect(() => {
    if (!busy) api.getTrack(clip.id).then(setTrack);
  }, [clip.id, busy]);

  const start = async () => {
    setError(null);
    try {
      await api.analyze(clip.id);
      onJobStarted();
    } catch (e) {
      setError(String(e));
    }
  };

  const stats = useMemo(() => {
    if (!track) return null;
    const total = track.points.length;
    const detected = track.raw_detections.filter(Boolean).length;
    const tracked = track.points.filter(Boolean).length;
    return { total, detected, tracked, segments: track.segments.length };
  }, [track]);

  return (
    <div>
      {!busy && (
        <button className="upload" style={{ width: "auto" }} onClick={start}>
          {track ? "Re-run analysis" : "Analyze (ball tracking)"}
        </button>
      )}
      {error && <p className="calib-error">{error}</p>}

      {trailDone && (
        <>
          <h3>Trail render</h3>
          <video src={api.trailVideoUrl(clip.id)} controls className="player" />
        </>
      )}

      {track && stats && (
        <>
          <h3>Track debug</h3>
          <p className="clip-details">
            Ball detected in {stats.detected}/{stats.total} frames (
            {Math.round((100 * stats.detected) / Math.max(stats.total, 1))}%),
            tracked {stats.tracked} after gating/interpolation, {stats.segments}{" "}
            segment{stats.segments === 1 ? "" : "s"}.
          </p>
          <DebugScrubber clip={clip} track={track} frameIdx={frameIdx} setFrameIdx={setFrameIdx} />
        </>
      )}
    </div>
  );
}

function DebugScrubber({
  clip,
  track,
  frameIdx,
  setFrameIdx,
}: {
  clip: Clip;
  track: TrackData;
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
      <input
        type="range"
        min={0}
        max={n - 1}
        value={frameIdx}
        onChange={(e) => setFrameIdx(Number(e.target.value))}
      />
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
      <p className="clip-details">
        red ring = raw detection · green dot = smoothed track · yellow = tail
      </p>
    </div>
  );
}
