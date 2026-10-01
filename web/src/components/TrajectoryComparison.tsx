import { useEffect, useState } from "react";
import { api, Job, TrajectoryComparisonData } from "../api";

export default function TrajectoryComparison({ clipId, jobs, onJobStarted, onSeek }: {
  clipId: string;
  jobs: Job[];
  onJobStarted: () => void;
  onSeek: (frame: number) => void;
}) {
  const [data, setData] = useState<TrajectoryComparisonData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const busy = jobs.some((j) => ["pending", "running", "cancelling"].includes(j.status));
  const version = jobs.map((j) => `${j.id}:${j.status}`).join(",");
  useEffect(() => {
    let alive = true;
    setData(null);
    api.getTrajectoryComparison(clipId).then((r) => {
      if (alive) { setData(r); setError(null); }
    })
      .catch((e) => { if (alive) setError(String(e)); });
    return () => { alive = false; };
  }, [clipId, version]);
  const build = async () => {
    setSubmitting(true); setError(null);
    try {
      await api.compareTrajectory(clipId);
      onJobStarted();
    } catch (e) {
      setError(String(e));
    } finally {
      setSubmitting(false);
    }
  };
  const job = [...jobs].reverse().find((j) => j.stage === "reconstruct_trajectory");
  const reason = (code: string | null) => ({
    below_floor: "Predicted ball passes below the floor",
    unstable_trajectory: "Predicted flight is too irregular",
    implausible_acceleration: "Predicted flight changes speed too abruptly",
    insufficient_observed_points: "Too few ball observations",
    contact_occluded: "Contact obscured",
    poor_calibration: "Calibration needs improvement",
    insufficient_trajectory_support: "Trajectory too incomplete",
  }[code ?? ""] ?? "Unvalidated speed");
  return <section className="section section-pad">
    <div className="court-head">
      <h2 className="section-title" style={{ flex: 1 }}>TRAJECTORY EXPERIMENT</h2>
      <button className="btn-small" onClick={build} disabled={busy || submitting}>
        {submitting ? "starting…" : "compare"}
      </button>
    </div>
    <p className="section-sub">
      Experimental estimates for comparison. Accuracy on real footage has not been established.
      Published speeds and exports keep the current estimator.
    </p>
    {job && ["pending", "running", "cancelling"].includes(job.status) &&
      <p className="section-sub">{job.status} · {Math.round(job.progress * 100)}%</p>}
    {(error || job?.status === "error") &&
      <p className="error-text">{error || job?.error}</p>}
    {data && <>
      <p className="section-sub">{data.shots.filter((s) => s.speed_kmh != null).length} / {data.shots.length} hits estimated.</p>
      <div style={{ maxHeight: 260, overflow: "auto" }}>
        <table style={{ width: "100%", textAlign: "left" }}>
          <thead><tr><th>Hit</th><th>Current</th><th>Candidate</th></tr></thead>
          <tbody>{data.shots.map((s, i) => <tr key={`${s.frame}:${i}`}>
            <td><button className="btn-small" onClick={() => s.frame != null && onSeek(s.frame)}>{i + 1}</button></td>
            <td className="num">{s.baseline_kmh == null ? "—" : `${Math.round(s.baseline_kmh)} km/h`}</td>
            <td className="num" title={reason(s.reason)}>{s.speed_kmh == null ? "—" : `${Math.round(s.speed_kmh)} km/h`}</td>
          </tr>)}</tbody>
        </table>
      </div>
      <p className="section-sub"><a href={api.trajectoryUrl(clipId)} download>Download 3D path and comparison</a></p>
    </>}
  </section>;
}
