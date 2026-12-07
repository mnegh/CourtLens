# CourtLens

CourtLens turns a single fixed-camera video of a padel or tennis match into match data: ball speed and spin, bounce locations, hits and stroke types, rallies, and the score. It also renders a replay video with ball trails, impact markers, a scoreboard and a minimap.

I built it for amateur footage: one phone or venue camera, often mounted low and off-center, with the ball regularly hidden behind players.

## Pipeline

You upload a clip and calibrate the court, by hand or automatically. A background worker then detects the ball and the players, tracks the ball, finds hits and bounces, estimates speed and spin, classifies strokes, scores the rallies and renders the replay.

Every result can be corrected in the web app, and the later stages re-run from your edit.

## Stack

The backend is Python 3.12 with FastAPI, SQLite (via SQLModel), PyTorch, LightGBM and OpenCV. The frontend is React and TypeScript on Vite. The ball detector runs on PyTorch by default, or on ONNX Runtime if you set `COURTLENS_BALL_BACKEND=ort`.

## Running it

You need uv, Node 18+ and ffmpeg. An NVIDIA GPU is strongly recommended.

```bash
make install   # Python deps (uv) and web deps (npm)
make dev       # API on :8008, the worker, and the web app on :5173
```

Then open http://localhost:5173.

The trained models aren't included. ViTPose+, RF-DETR and DINOv2 download their weights on first use, but the ball, court, event, stroke and speed models are loaded from `data/weights/` (for example `wasb_ball.pt`, `court_hrnet.pt`, `event_lgbm_padel.txt` and `stroke_lgbm_padel.txt`). The app starts without them, but you can't analyse a clip.

The tests don't need any weights:

```bash
make test
```

## Layout

```
server/courtlens/
  api/        REST endpoints and job progress (SSE)
  court/      court specs, calibration, auto-calibration
  models_ml/  model wrappers and feature builders
  pipeline/   the analysis stages
  effects/    the rendered overlays
  worker.py   job queue and stage chaining
server/tests/ unit and regression tests, with fixtures from real clips
web/          the React app
```

## Credits

- Ball detection is based on [WASB-SBDT](https://github.com/nttcom/WASB-SBDT) (MIT). Its HRNet backbone is vendored in `server/courtlens/models_ml/hrnet.py` with the original license header.
- The padel stroke and event models are trained on the PadelTracker100 dataset (CC BY 4.0), and the tennis stroke model on THETIS.
- Pose comes from ViTPose+, player detection from RF-DETR, and the live-play features from DINOv2.
- The overlays use the Barlow typeface (SIL Open Font License, see `server/courtlens/effects/fonts/OFL.txt`).
