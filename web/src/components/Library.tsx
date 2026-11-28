import { useRef, useState } from "react";
import { api, Clip, Job } from "../api";
import { fmtSeconds } from "./ui";

/** Mirrors ALLOWED_SUFFIXES in server/courtlens/api/clips.py — the browse
 *  dialog's accept filter is advisory and drag-and-drop bypasses it, so
 *  the extension is checked here before anything is uploaded. */
const ALLOWED_EXTENSIONS = [".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"];

/** Pipeline stage order mirrors the worker CHAIN (server/courtlens/worker.py). */
const STAGES: [string, string][] = [
  ["detect_ball", "Ball detection"],
  ["detect_players", "Players"],
  ["detect_play_state", "Play state"],
  ["build_track", "Tracking"],
  ["detect_events", "Events"],
  ["infer_spin", "Spin"],
  ["classify_strokes", "Strokes"],
  ["segment_rallies", "Rallies"],
  ["render_fx", "Render"],
];

function lastJobPerStage(jobs: Job[]): Map<string, Job> {
  const m = new Map<string, Job>();
  for (const j of jobs) m.set(j.stage, j); // jobs come ordered by created_at
  return m;
}

function fmtDate(iso: string): string {
  const d = new Date(iso);
  return d.toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}

function ClipCard({
  clip,
  jobs,
  onOpen,
  onDelete,
  onAnalyze,
  onCancel,
}: {
  clip: Clip;
  jobs: Job[];
  onOpen: () => void;
  onDelete: () => void;
  onAnalyze: () => void;
  onCancel: () => void;
}) {
  const [stagesOpen, setStagesOpen] = useState(false);
  const [thumbOk, setThumbOk] = useState(true);

  const byStage = lastJobPerStage(jobs);
  const busy = jobs.some((j) => j.status === "pending" || j.status === "running" || j.status === "cancelling");
  const failedJob = jobs.find((j) => j.status === "error" && j.stage !== "reconstruct_trajectory");
  const comparison = jobs.find((j) => j.stage === "reconstruct_trajectory" &&
    ["pending", "running", "cancelling"].includes(j.status));
  const analyzed = byStage.has("detect_ball");
  const needsAnalysis = clip.status === "ready" && !analyzed && !busy;

  let chip: { cls: string; label: string };
  if (clip.status === "error" || (failedJob && !busy))
    chip = { cls: "error", label: "ERROR" };
  else if (busy) chip = { cls: "analyzing", label: comparison ? "COMPARING" : "ANALYZING" };
  else if (clip.status === "ingesting") chip = { cls: "ingesting", label: "INGESTING" };
  else if (clip.status === "uploaded") chip = { cls: "uploaded", label: "UPLOADED" };
  else if (needsAnalysis) chip = { cls: "uploaded", label: "UPLOADED" };
  else chip = { cls: "ready", label: "READY" };

  // overall progress across the fixed 8-stage chain
  let overall = 0;
  let runningIdx = -1;
  STAGES.forEach(([id], i) => {
    const j = byStage.get(id);
    if (!j) return;
    if (j.status === "done") overall += 1;
    else if (j.status === "running") {
      overall += j.progress;
      runningIdx = i;
    }
  });
  const overallPct = Math.round((comparison ? comparison.progress : overall / STAGES.length) * 100);
  const summary = comparison ? `Trajectory comparison · ${comparison.status}` :
    runningIdx >= 0
      ? `Stage ${runningIdx + 1} of ${STAGES.length} — ${STAGES[runningIdx][1].toLowerCase()}`
      : "Queued…";

  const errorMsg =
    clip.status === "error"
      ? clip.warning || "Ingest failed."
      : failedJob
        ? `${failedJob.stage} failed — ${failedJob.error || "unknown error"}`
        : null;

  return (
    <div
      className={errorMsg ? "clip-card error" : "clip-card"}
      onClick={() => clip.status === "ready" && onOpen()}
    >
      <div className="clip-thumb">
        {clip.status === "ready" && thumbOk ? (
          <img
            src={api.frameUrl(clip.id, Math.min(1, clip.duration_s ?? 0) / 2)}
            alt=""
            loading="lazy"
            onError={() => setThumbOk(false)}
          />
        ) : (
          <span className="thumb-label">
            {clip.status === "ingesting" ? "reading metadata…" : "no preview"}
          </span>
        )}
        {clip.duration_s != null && (
          <span className="thumb-badge right num">{fmtSeconds(clip.duration_s)}</span>
        )}
        <span className="thumb-badge left">
          {clip.height ? `${clip.height}p` : "—"}
          {clip.fps ? ` · ${Math.round(clip.fps)}fps` : ""}
        </span>
      </div>
      <div className="clip-card-body">
        <div className="clip-card-title-row">
          <div className="clip-card-name">{clip.original_name}</div>
          <span className={`chip ${chip.cls}`}>{chip.label}</span>
          <button
            className="clip-delete"
            title="Delete clip"
            onClick={(e) => {
              e.stopPropagation();
              if (window.confirm(`Delete ${clip.original_name}?`)) onDelete();
            }}
          >
            ✕
          </button>
        </div>
        <div className="clip-card-date">{fmtDate(clip.created_at)}</div>

        {busy && (
          <div className="pipeline">
            <div className="pipeline-bar-row">
              <div className="pipeline-bar">
                <div style={{ width: `${overallPct}%` }} />
              </div>
              <span className="pipeline-pct num">{overallPct}%</span>
            </div>
            <div className="pipeline-meta">
              <span className="pipeline-summary">{summary}</span>
              <button
                className="pipeline-toggle"
                onClick={(e) => {
                  e.stopPropagation();
                  setStagesOpen(!stagesOpen);
                }}
              >
                {stagesOpen ? "hide stages ▴" : "show stages ▾"}
              </button>
              <button
                className="pipeline-toggle cancel"
                title="Cancel the remaining pipeline stages"
                onClick={(e) => {
                  e.stopPropagation();
                  onCancel();
                }}
              >
                cancel ✕
              </button>
            </div>
            {stagesOpen && (
              <div className="pipeline-stages">
                {STAGES.map(([id, label]) => {
                  const j = byStage.get(id);
                  let icon = "○",
                    iconColor = "#3a3e33",
                    fg = "#565b4e",
                    detail = "queued";
                  if (j?.status === "done") {
                    icon = "✓";
                    iconColor = "#3ecf6e";
                    fg = "#969b8c";
                    detail = "done";
                  } else if (j?.status === "running") {
                    icon = "◐";
                    iconColor = "#d4f53a";
                    fg = "#e9ebe2";
                    detail = `${Math.round(j.progress * 100)}%`;
                  } else if (j?.status === "error") {
                    icon = "✕";
                    iconColor = "#ff5a5a";
                    fg = "#ff9b9b";
                    detail = "failed";
                  }
                  return (
                    <div className="pipeline-stage" key={id}>
                      <span className="icon" style={{ color: iconColor }}>
                        {icon}
                      </span>
                      <span className="label" style={{ color: fg }}>
                        {label}
                      </span>
                      <span className="detail num">{detail}</span>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {errorMsg && !busy && (
          <div className="card-error">
            <span className="x">✕</span>
            <div style={{ flex: 1 }}>
              <div className="msg">{errorMsg}</div>
              {clip.status === "ready" && (
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    onAnalyze();
                  }}
                >
                  Retry analysis
                </button>
              )}
            </div>
          </div>
        )}
        {!errorMsg && clip.warning && (
          <div className="card-warning">⚠ {clip.warning}</div>
        )}

        {needsAnalysis && !errorMsg && (
          <button
            className="btn-analyze"
            onClick={(e) => {
              e.stopPropagation();
              onAnalyze();
            }}
          >
            ANALYZE CLIP
          </button>
        )}
      </div>
    </div>
  );
}

export default function Library({
  clips,
  jobsByClip,
  uploading,
  onOpen,
  onDelete,
  onAnalyze,
  onCancel,
  onUpload,
}: {
  clips: Clip[];
  jobsByClip: Record<string, Job[]>;
  uploading: boolean;
  onOpen: (id: string) => void;
  onDelete: (id: string) => void;
  onAnalyze: (id: string) => void;
  onCancel: (id: string) => void;
  onUpload: (files: FileList | null) => void | Promise<void>;
}) {
  const fileInput = useRef<HTMLInputElement>(null);
  const [drag, setDrag] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const totalS = clips.reduce((a, c) => a + (c.duration_s ?? 0), 0);

  const handleFiles = (files: FileList | null) => {
    setUploadError(null);
    if (!files || files.length === 0) return;
    const name = files[0].name;
    const dot = name.lastIndexOf(".");
    const ext = dot >= 0 ? name.slice(dot).toLowerCase() : "";
    if (!ALLOWED_EXTENSIONS.includes(ext)) {
      setUploadError(
        `${name}: ${ext ? `"${ext}" isn't a supported video format` : "file has no extension"} — allowed: ${ALLOWED_EXTENSIONS.join(", ")}`,
      );
      return;
    }
    Promise.resolve(onUpload(files)).catch((e) =>
      setUploadError(`Upload failed — ${String(e instanceof Error ? e.message : e)}`),
    );
  };

  return (
    <main className="library">
      <div className="library-head">
        <h1>YOUR CLIPS</h1>
        <span className="sub num">
          {clips.length} clip{clips.length === 1 ? "" : "s"}
          {totalS > 0 ? ` · ${fmtSeconds(totalS)} total` : ""}
        </span>
      </div>

      <div
        className={drag ? "dropzone drag" : "dropzone"}
        onClick={() => fileInput.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          handleFiles(e.dataTransfer.files);
        }}
      >
        <div className="dropzone-icon">{uploading ? "…" : "↑"}</div>
        <div>
          <div className="dropzone-title">
            {uploading
              ? "Uploading…"
              : "Drop a match video here, or click to browse"}
          </div>
          <div className="dropzone-sub">
            MP4 / MOV / MKV / AVI / WebM · phone or court camera · 10 s – 5 min
            works best
          </div>
        </div>
        <input
          ref={fileInput}
          type="file"
          accept={ALLOWED_EXTENSIONS.join(",")}
          hidden
          onChange={(e) => {
            handleFiles(e.target.files);
            e.target.value = ""; // re-selecting the same file fires again
          }}
        />
      </div>
      {uploadError && (
        <p className="error-text" style={{ marginTop: -20, marginBottom: 26 }}>
          ✕ {uploadError}
        </p>
      )}

      {clips.length === 0 && (
        <p className="empty">Upload a padel or tennis clip to get started.</p>
      )}
      <div className="clip-grid">
        {clips.map((c) => (
          <ClipCard
            key={c.id}
            clip={c}
            jobs={jobsByClip[c.id] ?? []}
            onOpen={() => onOpen(c.id)}
            onDelete={() => onDelete(c.id)}
            onAnalyze={() => onAnalyze(c.id)}
            onCancel={() => onCancel(c.id)}
          />
        ))}
      </div>
    </main>
  );
}
