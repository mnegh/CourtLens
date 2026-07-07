import { useCallback, useEffect, useRef, useState } from "react";
import { api, Clip, Job } from "./api";
import AnalysisView from "./components/AnalysisView";
import CalibrationCanvas from "./components/CalibrationCanvas";
import ScorePanel from "./components/ScorePanel";

function fmtDuration(s: number | null): string {
  if (s == null) return "–";
  const m = Math.floor(s / 60);
  return `${m}:${Math.round(s % 60)
    .toString()
    .padStart(2, "0")}`;
}

function ClipRow({
  clip,
  selected,
  onSelect,
  onDelete,
}: {
  clip: Clip;
  selected: boolean;
  onSelect: () => void;
  onDelete: () => void;
}) {
  return (
    <li className={selected ? "clip-row selected" : "clip-row"} onClick={onSelect}>
      <span className="clip-name">{clip.original_name}</span>
      <span className={`badge status-${clip.status}`}>{clip.status}</span>
      <span className="clip-meta">
        {clip.fps ? `${Math.round(clip.fps)}fps · ` : ""}
        {fmtDuration(clip.duration_s)}
      </span>
      <button
        className="delete"
        title="Delete clip"
        onClick={(e) => {
          e.stopPropagation();
          onDelete();
        }}
      >
        ✕
      </button>
    </li>
  );
}

function JobProgress({ jobs }: { jobs: Job[] }) {
  const active = jobs.find((j) => j.status === "running" || j.status === "pending");
  const failed = jobs.find((j) => j.status === "error");
  if (failed)
    return (
      <div className="job error">
        {failed.stage} failed: {failed.error}
      </div>
    );
  if (!active) return null;
  return (
    <div className="job">
      <span>
        {active.stage} {active.status === "pending" ? "(queued)" : ""}
      </span>
      <progress value={active.progress} max={1} />
      <span>{Math.round(active.progress * 100)}%</span>
    </div>
  );
}

export default function App() {
  const [clips, setClips] = useState<Clip[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [uploading, setUploading] = useState(false);
  const [tab, setTab] = useState<"video" | "calibrate" | "analysis" | "score">(
    "video",
  );
  const fileInput = useRef<HTMLInputElement>(null);

  const selected = clips.find((c) => c.id === selectedId) ?? null;

  const refresh = useCallback(async () => {
    const list = await api.listClips();
    setClips(list);
    return list;
  }, []);

  useEffect(() => {
    refresh().then((list) => {
      if (list.length > 0) setSelectedId((id) => id ?? list[0].id);
    });
  }, [refresh]);

  const [pollNonce, setPollNonce] = useState(0);

  // Poll while the selected clip has unfinished jobs.
  useEffect(() => {
    void pollNonce;
    if (!selectedId) return;
    let stop = false;
    const tick = async () => {
      if (stop) return;
      const js = await api.clipJobs(selectedId);
      if (stop) return;
      setJobs(js);
      const busy = js.some((j) => j.status === "pending" || j.status === "running");
      if (busy) {
        setTimeout(tick, 1000);
      } else {
        refresh();
      }
    };
    tick();
    return () => {
      stop = true;
    };
  }, [selectedId, refresh, pollNonce]);

  async function handleUpload(files: FileList | null) {
    if (!files || files.length === 0) return;
    setUploading(true);
    try {
      const clip = await api.uploadClip(files[0]);
      await refresh();
      setSelectedId(clip.id);
    } finally {
      setUploading(false);
      if (fileInput.current) fileInput.current.value = "";
    }
  }

  async function handleDelete(id: string) {
    await api.deleteClip(id);
    const list = await refresh();
    if (selectedId === id) setSelectedId(list[0]?.id ?? null);
  }

  return (
    <div className="layout">
      <aside>
        <h1>🎾 courtlens</h1>
        <button
          className="upload"
          disabled={uploading}
          onClick={() => fileInput.current?.click()}
        >
          {uploading ? "Uploading…" : "Upload clip"}
        </button>
        <input
          ref={fileInput}
          type="file"
          accept="video/*"
          hidden
          onChange={(e) => handleUpload(e.target.files)}
        />
        <ul className="clip-list">
          {clips.map((c) => (
            <ClipRow
              key={c.id}
              clip={c}
              selected={c.id === selectedId}
              onSelect={() => setSelectedId(c.id)}
              onDelete={() => handleDelete(c.id)}
            />
          ))}
        </ul>
      </aside>
      <main>
        {selected ? (
          <>
            <h2>{selected.original_name}</h2>
            <JobProgress jobs={jobs} />
            {selected.warning && <div className="warning">⚠ {selected.warning}</div>}
            {selected.status === "ready" && (
              <>
                <nav className="tabs">
                  <button
                    className={tab === "video" ? "tab active" : "tab"}
                    onClick={() => setTab("video")}
                  >
                    Video
                  </button>
                  <button
                    className={tab === "calibrate" ? "tab active" : "tab"}
                    onClick={() => setTab("calibrate")}
                  >
                    Calibrate
                  </button>
                  <button
                    className={tab === "analysis" ? "tab active" : "tab"}
                    onClick={() => setTab("analysis")}
                  >
                    Analysis
                  </button>
                  <button
                    className={tab === "score" ? "tab active" : "tab"}
                    onClick={() => setTab("score")}
                  >
                    Score
                  </button>
                </nav>
                {tab === "video" && (
                  <>
                    <video
                      key={selected.id}
                      src={api.videoUrl(selected.id)}
                      controls
                      className="player"
                    />
                    <p className="clip-details">
                      {selected.width}×{selected.height} ·{" "}
                      {selected.fps?.toFixed(2)} fps · {selected.frame_count}{" "}
                      frames · {selected.has_audio ? "audio ✓" : "no audio"}
                    </p>
                  </>
                )}
                {tab === "calibrate" && (
                  <CalibrationCanvas key={selected.id} clip={selected} />
                )}
                {tab === "analysis" && (
                  <AnalysisView
                    key={selected.id}
                    clip={selected}
                    jobs={jobs}
                    onJobStarted={() => setPollNonce((v) => v + 1)}
                  />
                )}
                {tab === "score" && <ScorePanel key={selected.id} clip={selected} />}
              </>
            )}
          </>
        ) : (
          <p className="empty">Upload a padel clip to get started.</p>
        )}
      </main>
    </div>
  );
}
