import { useCallback, useEffect, useState } from "react";
import { api, CalibrationData, Clip, Job } from "./api";
import AnalysisView from "./components/AnalysisView";
import CalibrationCanvas from "./components/CalibrationCanvas";
import Library from "./components/Library";
import { Seg } from "./components/ui";

function statusChip(clip: Clip, jobs: Job[]): { cls: string; label: string } {
  const busy = jobs.some((j) => j.status === "pending" || j.status === "running");
  if (clip.status === "error") return { cls: "error", label: "ERROR" };
  if (busy) return { cls: "analyzing", label: "ANALYZING" };
  if (clip.status === "ingesting") return { cls: "ingesting", label: "INGESTING" };
  if (clip.status === "uploaded") return { cls: "uploaded", label: "UPLOADED" };
  return { cls: "ready", label: "READY" };
}

export default function App() {
  const [clips, setClips] = useState<Clip[]>([]);
  const [jobsByClip, setJobsByClip] = useState<Record<string, Job[]>>({});
  const [openId, setOpenId] = useState<string | null>(null);
  const [tab, setTab] = useState<"analysis" | "calibrate">("analysis");
  const [cal, setCal] = useState<CalibrationData | null>(null);
  const [uploading, setUploading] = useState(false);
  const [pollNonce, setPollNonce] = useState(0);

  const open = clips.find((c) => c.id === openId) ?? null;

  // Poll clips + jobs; fast while anything is running, slow when idle.
  // Jobs are only refetched for clips that might still change (ingesting/
  // uploaded, or with a pending/running job) — a settled clip's job list
  // is immutable until the user triggers an action, and every action goes
  // through bumpPoll() which restarts with one full fetch.
  useEffect(() => {
    let stop = false;
    let timer: number | undefined;
    let known: Record<string, Job[]> = {};
    let fetchAll = true;
    const tick = async () => {
      if (stop) return;
      try {
        const list = await api.listClips();
        if (stop) return;
        setClips(list);
        const wanted = list.filter(
          (c) =>
            fetchAll ||
            c.status === "ingesting" ||
            c.status === "uploaded" ||
            !(c.id in known) ||
            known[c.id].some(
              (j) => j.status === "pending" || j.status === "running",
            ),
        );
        fetchAll = false;
        const entries = await Promise.all(
          wanted.map(async (c) => [c.id, await api.clipJobs(c.id)] as const),
        );
        if (stop) return;
        const ids = new Set(list.map((c) => c.id));
        known = Object.fromEntries(
          Object.entries(known).filter(([id]) => ids.has(id)),
        );
        for (const [id, js] of entries) known[id] = js;
        setJobsByClip(known);
        const busy =
          list.some((c) => c.status === "ingesting" || c.status === "uploaded") ||
          Object.values(known).some((js) =>
            js.some((j) => j.status === "pending" || j.status === "running"),
          );
        timer = window.setTimeout(tick, busy ? 1500 : 8000);
      } catch {
        timer = window.setTimeout(tick, 5000);
      }
    };
    tick();
    return () => {
      stop = true;
      window.clearTimeout(timer);
    };
  }, [pollNonce]);

  // Calibration status for the top-bar chip (refetched when leaving the
  // calibrate tab so a fresh calibration shows up immediately).
  useEffect(() => {
    if (!openId) {
      setCal(null);
      return;
    }
    api
      .getCalibration(openId)
      .then(setCal)
      .catch(() => setCal(null));
  }, [openId, tab]);

  const bumpPoll = useCallback(() => setPollNonce((v) => v + 1), []);

  const handleUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setUploading(true);
    try {
      await api.uploadClip(files[0]);
      bumpPoll();
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (id: string) => {
    await api.deleteClip(id);
    if (openId === id) setOpenId(null);
    bumpPoll();
  };

  const handleAnalyze = async (id: string) => {
    await api.analyze(id);
    bumpPoll();
  };

  const goLibrary = () => {
    setOpenId(null);
    setTab("analysis");
  };

  const openJobs = openId ? (jobsByClip[openId] ?? []) : [];

  return (
    <div className="shell">
      <header className="topbar">
        <button className="brand" onClick={goLibrary}>
          <span className="brand-ball" />
          <span className="brand-name">COURTLENS</span>
        </button>
        <div className="topbar-sep" />
        {!open ? (
          <span className="topbar-context">Clip library</span>
        ) : (
          <div className="crumbs">
            <a
              href="#"
              className="topbar-context"
              onClick={(e) => {
                e.preventDefault();
                goLibrary();
              }}
            >
              Library
            </a>
            <span className="slash">/</span>
            <span className="current">{open.original_name}</span>
            {(() => {
              const chip = statusChip(open, openJobs);
              return <span className={`chip ${chip.cls}`}>{chip.label}</span>;
            })()}
            {cal && <span className="chip accent">CALIBRATED ✓</span>}
          </div>
        )}
        <div className="spacer" />
        <span className="topbar-tag num">padel · beta</span>
      </header>

      {!open ? (
        <Library
          clips={clips}
          jobsByClip={jobsByClip}
          uploading={uploading}
          onOpen={(id) => {
            setOpenId(id);
            setTab("analysis");
          }}
          onDelete={handleDelete}
          onAnalyze={handleAnalyze}
          onUpload={handleUpload}
        />
      ) : (
        <main className="clip-screen">
          <div className="clip-nav">
            <Seg
              options={[
                { value: "analysis" as const, label: "Analysis" },
                { value: "calibrate" as const, label: "Calibration" },
              ]}
              value={tab}
              onChange={setTab}
            />
            {open.warning && (
              <span className="section-sub" style={{ color: "#ffd84d" }}>
                ⚠ {open.warning}
              </span>
            )}
            {!cal && tab === "analysis" && (
              <span className="section-sub">
                Not calibrated — <a href="#" onClick={(e) => { e.preventDefault(); setTab("calibrate"); }}>calibrate the court</a>{" "}
                to unlock km/h speeds, the bounce map and stats.
              </span>
            )}
          </div>
          {tab === "analysis" ? (
            <AnalysisView
              key={open.id}
              clip={open}
              jobs={openJobs}
              onJobStarted={bumpPoll}
            />
          ) : (
            <CalibrationCanvas key={open.id} clip={open} />
          )}
        </main>
      )}
    </div>
  );
}
