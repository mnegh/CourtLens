import { useCallback, useEffect, useState } from "react";
import { api, CalibrationData, Clip, Job } from "./api";
import AnalysisView from "./components/AnalysisView";
import CalibrationCanvas from "./components/CalibrationCanvas";
import Library from "./components/Library";
import { Seg } from "./components/ui";

function statusChip(clip: Clip, jobs: Job[]): { cls: string; label: string } {
  const busy = jobs.some((j) => j.status === "pending" || j.status === "running" || j.status === "cancelling");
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

  // Job progress arrives over SSE (/api/jobs/stream sends per-clip job
  // lists whenever they change); each message also refreshes the clip list
  // so status flips ride along. A slow poller is the fallback while the
  // stream is down (EventSource reconnects on its own). bumpPoll() restarts
  // everything with a fresh full fetch after user actions.
  useEffect(() => {
    let stop = false;
    let timer: number | undefined;
    let known: Record<string, Job[]> = {};
    let esLive = false;

    const refreshClips = () =>
      api.listClips().then((list) => {
        if (!stop) setClips(list);
        return list;
      });

    const es = new EventSource("/api/jobs/stream");
    es.onopen = () => {
      esLive = true;
    };
    es.onerror = () => {
      esLive = false;
    };
    es.onmessage = (m) => {
      if (stop) return;
      const delta = JSON.parse(m.data) as Record<string, Job[]>;
      known = { ...known };
      for (const [id, js] of Object.entries(delta)) {
        if (js.length === 0) delete known[id];
        else known[id] = js;
      }
      setJobsByClip(known);
      refreshClips().catch(() => {});
    };

    const tick = async () => {
      if (stop) return;
      try {
        if (!esLive) {
          const list = await refreshClips();
          const entries = await Promise.all(
            list.map(async (c) => [c.id, await api.clipJobs(c.id)] as const),
          );
          if (stop) return;
          known = Object.fromEntries(entries);
          setJobsByClip(known);
        }
      } catch {
        /* next tick retries */
      }
      timer = window.setTimeout(tick, 5000);
    };
    refreshClips().catch(() => {});
    tick();
    return () => {
      stop = true;
      es.close();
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
    try {
      await api.deleteClip(id);
      if (openId === id) setOpenId(null);
      bumpPoll();
    } catch (e) {
      window.alert(String(e));
    }
  };

  const handleAnalyze = async (id: string) => {
    await api.analyze(id);
    bumpPoll();
  };

  const handleCancel = async (id: string) => {
    await api.cancelJobs(id);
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
          onCancel={handleCancel}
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
