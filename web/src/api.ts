export interface Clip {
  id: string;
  original_name: string;
  status: "uploaded" | "ingesting" | "ready" | "error";
  fps: number | null;
  width: number | null;
  height: number | null;
  duration_s: number | null;
  frame_count: number | null;
  has_audio: boolean | null;
  warning: string | null;
  created_at: string;
}

export interface Job {
  id: string;
  clip_id: string;
  stage: string;
  status: "pending" | "running" | "cancelling" | "cancelled" | "done" | "error";
  progress: number;
  error: string | null;
  created_at: string;
  updated_at: string;
}

export interface CourtKeypoint {
  id: string;
  label: string;
  xyz: [number, number, number];
  priority: number;
}

export interface CourtSpec {
  sport: string;
  width: number;
  length: number;
  keypoints: CourtKeypoint[];
  lines: [[number, number, number], [number, number, number]][];
}

export interface CalibrationData {
  id: string;
  clip_id: string;
  sport: string;
  points: Record<string, [number, number]>;
  h_court_from_image: number[][];
  h_image_from_court: number[][];
  camera_matrix: number[][] | null;
  camera_position: number[] | null;
  pose_reproj_error_px: number | null;
  point_errors_px: Record<string, number>;
  dropped_points?: string[];
  flipped?: boolean;
  visible_court?: [number, number][] | null;
  overlay_lines: { points: [number, number][]; elevated: boolean }[];
}

export interface TrackData {
  fps: number;
  width: number;
  height: number;
  points: ([number, number] | null)[];
  segments: [number, number][];
  accepted: boolean[];
  raw_detections: ([number, number, number] | null)[];
}

export type PlayerId = "near_a" | "near_b" | "far_a" | "far_b";

export interface PlayersData {
  stride: number;
  fps: number;
  /** strided frame index -> court position + identity per detected player */
  frames: Record<string, { xy: [number, number]; pid: PlayerId | null }[]>;
}

export interface EventData {
  id: string;
  clip_id: string;
  frame: number;
  type: "hit" | "floor_bounce" | "wall_bounce";
  confidence: number;
  // review state; everything but "auto" is a training row (see db/models.py)
  source: "auto" | "manual" | "confirmed" | "rejected";
  court_x: number | null;
  court_y: number | null;
}

export interface ReviewFlag {
  event_id: string;
  frame: number;
  type: "hit" | "floor_bounce" | "wall_bounce";
  reason: string;
  detail: string;
}

export interface ReviewData {
  flags: ReviewFlag[];
  counts: Record<string, number>;
  reasons: Record<string, string>;
  reviewed: number;
  total: number;
}

export interface ShotData {
  id: string;
  clip_id: string;
  hit_frame: number;
  frames_used: number;
  speed_px_s: number | null;
  speed_kmh: number | null;
  speed_kmh_3d: number | null;
  spin: "topspin" | "backspin" | "flat" | "unknown" | null;
  spin_confidence: number | null;
  net_clearance_m: number | null;
  is_serve: boolean;
  player: "near" | "far" | null;
  player_id: PlayerId | null;
  stroke: string | null;
  stroke_confidence: number | null;
  confidence: number;
}

export interface SpeedSummary {
  count: number;
  avg_kmh?: number;
  max_kmh?: number;
  avg_kmh_3d?: number;
  max_kmh_3d?: number;
  avg_net_clearance_m?: number;
  in_box?: number; // serves whose first bounce landed in the service box
  box_calls?: number; // serves where a box call was possible
}

export interface SideMovement {
  distance_m: number;
  samples: number;
  mean_x: number | null;
  mean_y: number | null;
}

export interface PlayerMovement extends SideMovement {
  avg_speed_kmh: number;
}

// "depth/lane" landing counts plus own_half + total (see api/stats.py)
export type PlacementGrid = Record<string, number>;

export interface Placement {
  sides: Record<string, PlacementGrid>;
  players: Record<string, PlacementGrid> | null;
}

export interface ClipStats {
  sport: string;
  shots: SpeedSummary;
  serves: SpeedSummary;
  by_player: Record<string, SpeedSummary>;
  by_player_id: Record<
    string,
    SpeedSummary & { strokes?: Record<string, number> }
  > | null;
  bounce_zones: Record<string, number>;
  placement: Placement | null;
  line_calls: Record<string, number> | null;
  movement: {
    near?: SideMovement;
    far?: SideMovement;
    players?: Record<string, PlayerMovement>;
  } | null;
}

export interface ScoreSnapshot {
  points: Record<string, string>;
  games: Record<string, number>;
  sets: Record<string, number[]>;
  tiebreak: boolean;
  winner: string | null;
}

export interface RallyScore {
  id: string;
  index: number;
  start_frame: number;
  end_frame: number;
  winner: "near" | "far" | null;
  winner_source: "auto" | "manual";
  score_after: ScoreSnapshot | null;
}

export interface ScoreData {
  golden_point: boolean;
  best_of: number;
  stale: boolean;
  rallies: RallyScore[];
  final: ScoreSnapshot | null;
}

export interface CalibrationSource {
  clip_id: string;
  name: string;
  sport: string;
  created_at: string;
  width: number | null;
  height: number | null;
  has_pose: boolean;
}

export interface HighlightRally {
  index: number;
  file: string;
  start_frame: number;
  end_frame: number;
  duration_s: number;
  shots: number;
  top_speed_kmh: number | null;
  winner: string | null;
}

export interface HighlightsManifest {
  source: string;
  rallies: HighlightRally[];
  montage: { file: string; rallies: number[] } | null;
}

export interface TrajectoryComparisonData {
  mode: "comparison_only";
  shots: {
    frame: number | null;
    t: number;
    speed_kmh: number | null;
    baseline_kmh: number | null;
    method: string;
    reference: string;
    observed_points: number;
    reason: string | null;
    synthetic_error_band_kmh: [number, number] | null;
  }[];
  model_sha256: string;
  calibration_id: string;
  model_metadata: Record<string, unknown>;
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.json();
}

export const api = {
  compareTrajectory: (id: string) =>
    fetch(`/api/clips/${id}/trajectory/comparison`, { method: "POST" }).then((r) => json<Job>(r)),
  getTrajectoryComparison: (id: string) =>
    fetch(`/api/clips/${id}/trajectory/comparison`).then((r) =>
      r.status === 404 ? null : json<TrajectoryComparisonData>(r)),
  trajectoryUrl: (id: string) => `/api/clips/${id}/trajectory`,
  listClips: () => fetch("/api/clips").then((r) => json<Clip[]>(r)),
  getClip: (id: string) => fetch(`/api/clips/${id}`).then((r) => json<Clip>(r)),
  clipJobs: (id: string) =>
    fetch(`/api/clips/${id}/jobs`).then((r) => json<Job[]>(r)),
  deleteClip: async (id: string) => {
    const r = await fetch(`/api/clips/${id}`, { method: "DELETE" });
    if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  },
  uploadClip: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return fetch("/api/clips", { method: "POST", body: form }).then((r) =>
      json<Clip>(r),
    );
  },
  videoUrl: (id: string) => `/api/clips/${id}/video`,
  trailVideoUrl: (id: string) => `/api/clips/${id}/render/trail`,
  fxVideoUrl: (id: string, v?: string) =>
    `/api/clips/${id}/render/fx${v ? `?v=${encodeURIComponent(v)}` : ""}`,
  listEvents: (id: string) =>
    fetch(`/api/clips/${id}/events`).then((r) => json<EventData[]>(r)),
  createEvent: (id: string, frame: number, type: string) =>
    fetch(`/api/clips/${id}/events`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frame, type }),
    }).then((r) => json<EventData>(r)),
  updateEvent: (eventId: string, patch: { frame?: number; type?: string }) =>
    fetch(`/api/events/${eventId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    }).then((r) => json<EventData>(r)),
  deleteEvent: (eventId: string) =>
    fetch(`/api/events/${eventId}`, { method: "DELETE" }),
  confirmEvent: (eventId: string) =>
    fetch(`/api/events/${eventId}/confirm`, { method: "POST" }).then((r) =>
      json<EventData>(r),
    ),
  rejectEvent: (eventId: string) =>
    fetch(`/api/events/${eventId}/reject`, { method: "POST" }).then((r) =>
      json<EventData>(r),
    ),
  reviewQueue: (id: string) =>
    fetch(`/api/clips/${id}/events/review`).then((r) => json<ReviewData>(r)),
  listShots: (id: string) =>
    fetch(`/api/clips/${id}/shots`).then((r) => json<ShotData[]>(r)),
  getStats: (id: string) =>
    fetch(`/api/clips/${id}/stats`).then((r) =>
      r.status === 409 ? null : json<ClipStats>(r),
    ),
  rerender: (id: string) =>
    fetch(`/api/clips/${id}/render`, { method: "POST" }).then((r) => json<Job>(r)),
  getScore: (id: string) =>
    fetch(`/api/clips/${id}/score`).then((r) => json<ScoreData>(r)),
  updateScoreSettings: (id: string, golden_point: boolean, best_of: number) =>
    fetch(`/api/clips/${id}/score/settings`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ golden_point, best_of }),
    }).then((r) => json<ScoreData>(r)),
  heatmapUrl: (id: string, player?: string, v?: number) => {
    const q = [
      player && `player=${player}`,
      v ? `r=${v}` : "",
    ].filter(Boolean);
    return `/api/clips/${id}/heatmap${q.length ? `?${q.join("&")}` : ""}`;
  },
  getPlayers: (id: string) =>
    fetch(`/api/clips/${id}/players`).then((r) =>
      r.status === 404 ? null : json<PlayersData>(r),
    ),
  updateRally: (rallyId: string, winner: "near" | "far" | null) =>
    fetch(`/api/rallies/${rallyId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ winner }),
    }).then((r) => json<RallyScore>(r)),
  frameUrl: (id: string, t = 0) => `/api/clips/${id}/frame?t=${t}`,
  analyze: (id: string) =>
    fetch(`/api/clips/${id}/analyze`, { method: "POST" }).then((r) =>
      json<Job>(r),
    ),
  cancelJobs: (id: string) =>
    fetch(`/api/clips/${id}/jobs/cancel`, { method: "POST" }).then((r) =>
      json<{ cancelled: number }>(r),
    ),
  buildHighlights: (id: string) =>
    fetch(`/api/clips/${id}/highlights`, { method: "POST" }).then((r) =>
      json<Job>(r),
    ),
  getHighlights: (id: string) =>
    fetch(`/api/clips/${id}/highlights`).then((r) =>
      r.status === 404 ? null : json<HighlightsManifest>(r),
    ),
  highlightUrl: (id: string, file: string) =>
    `/api/clips/${id}/highlights/${file}`,
  getTrack: (id: string) =>
    fetch(`/api/clips/${id}/track`).then((r) =>
      r.status === 404 ? null : json<TrackData>(r),
    ),
  courtSpec: (sport: string) =>
    fetch(`/api/court/${sport}`).then((r) => json<CourtSpec>(r)),
  autoCalibration: (clipId: string, sport: string, frameT = 0) =>
    fetch(`/api/clips/${clipId}/calibration/auto?sport=${sport}&t=${frameT}`, {
      method: "POST",
    }).then((r) => json<CalibrationData>(r)),
  listCalibrations: () =>
    fetch("/api/calibrations").then((r) => json<CalibrationSource[]>(r)),
  copyCalibration: (clipId: string, fromClipId: string, refine = true) =>
    fetch(`/api/clips/${clipId}/calibration/copy`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ from_clip_id: fromClipId, refine }),
    }).then((r) => json<CalibrationData>(r)),
  getCalibration: (clipId: string) =>
    fetch(`/api/clips/${clipId}/calibration`).then((r) =>
      r.status === 404 ? null : json<CalibrationData>(r),
    ),
  createCalibration: (
    clipId: string,
    sport: string,
    points: Record<string, [number, number]>,
    refine = true,
    frameT = 0,
  ) =>
    fetch(`/api/clips/${clipId}/calibration`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sport, points, refine, frame_t: frameT }),
    }).then((r) => json<CalibrationData>(r)),
};
