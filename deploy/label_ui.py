#!/usr/bin/env python3
"""Live Conveyor Labeling & Episode Recording Web UI for Daksha Inference (ROBOTIS RLT / SmolVLA).

Runs in a background HTTP server thread during `infer_daksha.py robot --record-ui` with zero
impact on the 30 Hz control loop:
  * Serves live 3-camera MJPEG preview directly from ROS 2 compressed JPEG bytes (no re-encode!)
  * Continuous 20+ minute inference workflow:
      - Click an outcome button ([1] Success, [2] Slipped, [3] Missed Pick, [4] Did Not Pick,
        [5] Handover Fail) to instantly close & save the current episode in a background thread.
      - Failures automatically enter PAUSED / HUMAN RESET mode so frames of a human placing
        the parcel back onto the conveyor are IGNORED and never pollute training data.
      - Press [Space] ("Start Next Episode") once the parcel is back on the belt!
  * Saves each labeled episode to `<out>/rlt_episodes/ep_XXXX_<label>/`:
      data.npz (t, state, cmd, rho, flags, frame_idx), meta.json, cam_global.mp4,
      cam_gripper_left.mp4, cam_gripper_right.mp4 (ready for ROBOTIS RLT Stage 3-4!).
"""
from __future__ import annotations

import base64
import io
import json
import queue
import socket
import threading
import time
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

CAMS = ("cam_global", "cam_gripper_left", "cam_gripper_right")
LABELS = {
    "full_success":     {"title": "FULL TASK SUCCESS", "success": 1, "reward": 1.0,  "stage": "bin",          "auto_pause": False, "color": "#22c55e", "key": "1"},
    "right_grasp_fail": {"title": "RIGHT GRASP FAIL",  "success": 0, "reward": 0.35, "stage": "left_picked",  "auto_pause": True,  "color": "#ec4899", "key": "2"},
    "bin_drop_fail":    {"title": "BIN DROP FAIL",     "success": 0, "reward": 0.60, "stage": "right_picked", "auto_pause": True,  "color": "#06b6d4", "key": "3"},
    "slipped":          {"title": "SLIPPED",           "success": 0, "reward": 0.20, "stage": "slipped",      "auto_pause": True,  "color": "#f97316", "key": "4"},
    "missed_pick":      {"title": "MISSED PICK",       "success": 0, "reward": 0.0,  "stage": "missed_pick",  "auto_pause": True,  "color": "#ef4444", "key": "5"},
    "did_not_pick":     {"title": "DID NOT PICK",      "success": 0, "reward": 0.0,  "stage": "did_not_pick", "auto_pause": True,  "color": "#a855f7", "key": "6"},
}

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Daksha Live RL Labeler</title>
<style>
  :root {
    --bg: #0b1020; --card: #141b2d; --border: #24304d; --text: #e2e8f0; --muted: #94a3b8;
  }
  * { box-sizing: border-box; font-family: Inter, system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); padding: 14px; }
  .top { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 12px; }
  .title { font-size: 20px; font-weight: 700; letter-spacing: 0.2px; }
  .badge { padding: 8px 16px; border-radius: 999px; font-weight: 700; font-size: 14px; letter-spacing: 0.5px; }
  .rec { background: #dc2626; color: #fff; animation: pulse 1.4s infinite; }
  .paused { background: #f59e0b; color: #111827; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.65; } }
  .cams { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 12px; }
  .cam-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
  .cam-head { padding: 6px 10px; font-size: 12px; color: var(--muted); border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; }
  .cam-card img { width: 100%; height: 220px; object-fit: contain; background: #050811; display: block; }
  .stats { display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; margin-bottom: 12px; }
  .stat { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px; }
  .stat .k { font-size: 11px; color: var(--muted); text-transform: uppercase; }
  .stat .v { font-size: 18px; font-weight: 700; margin-top: 3px; }
  .controls { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px; margin-bottom: 12px; }
  .btn-row { display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; margin-bottom: 10px; }
  .btn-row2 { display: grid; grid-template-columns: 2fr 1fr 1fr 1fr 1fr; gap: 8px; }
  button {
    border: none; border-radius: 10px; padding: 14px 8px; font-size: 14px; font-weight: 700;
    color: #fff; cursor: pointer; transition: transform 0.06s, filter 0.1s;
  }
  button:hover { filter: brightness(1.1); }
  button:active { transform: scale(0.97); }
  .b-success { background: #16a34a; }
  .b-rgrasp { background: #db2777; }
  .b-bindrop { background: #0891b2; }
  .b-slipped { background: #ea580c; }
  .b-missed { background: #dc2626; }
  .b-didnot { background: #9333ea; }
  .b-toggle-rec { background: #2563eb; font-size: 15px; }
  .b-toggle-pause { background: #d97706; color: #111; font-size: 15px; }
  .b-mark { background: #334155; }
  .b-discard { background: #475569; }
  .sub { display: block; font-size: 11px; font-weight: 500; opacity: 0.85; margin-top: 3px; }
  .bottom { display: grid; grid-template-columns: 1fr 1.6fr; gap: 12px; }
  .panel { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
  .panel h3 { margin: 0 0 8px 0; font-size: 14px; color: var(--muted); text-transform: uppercase; }
  .counts { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .cnt { background: #0f1628; border: 1px solid var(--border); border-radius: 8px; padding: 8px; text-align: center; }
  .cnt .n { font-size: 22px; font-weight: 800; }
  .cnt .l { font-size: 11px; color: var(--muted); }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; }
  .pill { padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; color: #fff; }
  .toast { position: fixed; bottom: 16px; right: 16px; background: #1e293b; border: 1px solid #475569;
           padding: 10px 16px; border-radius: 10px; font-weight: 600; display: none; }
  @media (max-width: 960px) {
    .cams, .btn-row, .bottom { grid-template-columns: 1fr; }
    .stats { grid-template-columns: repeat(3, 1fr); }
  }
</style>
</head>
<body>
  <div class="top">
    <div class="title">Daksha Live RL Labeler &amp; Recorder</div>
    <div id="modeBadge" class="badge paused">PAUSED — PLACE PARCEL &amp; PRESS SPACE</div>
  </div>

  <div class="cams">
    <div class="cam-card"><div class="cam-head"><span>cam_global</span><span id="hz0"></span></div><img id="img0" src="/cam/0" /></div>
    <div class="cam-card"><div class="cam-head"><span>cam_gripper_left</span><span id="hz1"></span></div><img id="img1" src="/cam/1" /></div>
    <div class="cam-card"><div class="cam-head"><span>cam_gripper_right</span><span id="hz2"></span></div><img id="img2" src="/cam/2" /></div>
  </div>

  <div class="stats">
    <div class="stat"><div class="k">Current Ep</div><div class="v" id="sEp">#1</div></div>
    <div class="stat"><div class="k">Ep Duration</div><div class="v" id="sDur">0.0 s</div></div>
    <div class="stat"><div class="k">Speed rho</div><div class="v" id="sRho">1.00x</div></div>
    <div class="stat"><div class="k">VLA Latency</div><div class="v" id="sVla">-- ms</div></div>
    <div class="stat"><div class="k">Left / Right Grip</div><div class="v" id="sGrip">-- / --</div></div>
    <div class="stat"><div class="k">Flags / Save Q</div><div class="v" id="sFlags">ok</div></div>
  </div>

  <div class="controls">
    <div class="btn-row">
      <button class="b-success" onclick="labelEp('full_success')">[1] FULL SUCCESS<span class="sub">Pick→Hand→Bin (+1.0)</span></button>
      <button class="b-rgrasp" onclick="labelEp('right_grasp_fail')">[2] RIGHT GRASP FAIL<span class="sub">Left OK, right missed (+0.35)</span></button>
      <button class="b-bindrop" onclick="labelEp('bin_drop_fail')">[3] BIN DROP FAIL<span class="sub">Right OK, missed bin (+0.60)</span></button>
      <button class="b-slipped" onclick="labelEp('slipped')">[4] SLIPPED<span class="sub">Dropped after pick (+0.20)</span></button>
      <button class="b-missed" onclick="labelEp('missed_pick')">[5] MISSED PICK<span class="sub">Closed in air (0.0)</span></button>
      <button class="b-didnot" onclick="labelEp('did_not_pick')">[6] DID NOT PICK<span class="sub">Hovered / stalled (0.0)</span></button>
    </div>
    <div class="btn-row2">
      <button id="toggleBtn" class="b-toggle-rec" onclick="toggleRec()">[SPACE] START RECORDING EPISODE</button>
      <button class="b-mark" onclick="markEvent('left_picked')">[L] Left Picked</button>
      <button class="b-mark" onclick="markEvent('right_grasped')">[R] Right Grasped</button>
      <button class="b-mark" onclick="markEvent('slip_moment')">[M] Slip Moment</button>
      <button class="b-discard" onclick="discardEp()">[D] Discard Ep</button>
    </div>
  </div>

  <div class="bottom">
    <div class="panel">
      <h3>Session Scoreboard (<span id="sRate">0%</span> full success)</h3>
      <div class="counts">
        <div class="cnt"><div class="n" style="color:#22c55e" id="c_full_success">0</div><div class="l">Full Success</div></div>
        <div class="cnt"><div class="n" style="color:#ec4899" id="c_right_grasp_fail">0</div><div class="l">Right Grasp Fail</div></div>
        <div class="cnt"><div class="n" style="color:#06b6d4" id="c_bin_drop_fail">0</div><div class="l">Bin Drop Fail</div></div>
        <div class="cnt"><div class="n" style="color:#f97316" id="c_slipped">0</div><div class="l">Slipped</div></div>
        <div class="cnt"><div class="n" style="color:#ef4444" id="c_missed_pick">0</div><div class="l">Missed Pick</div></div>
        <div class="cnt"><div class="n" style="color:#a855f7" id="c_did_not_pick">0</div><div class="l">Did Not Pick</div></div>
      </div>
    </div>
    <div class="panel">
      <h3>Recent Labeled Episodes</h3>
      <table>
        <thead><tr><th>Ep</th><th>Label</th><th>Dur</th><th>Frames</th><th>Markers</th></tr></thead>
        <tbody id="epTable"><tr><td colspan="5" style="color:#64748b">No episodes labeled yet.</td></tr></tbody>
      </table>
    </div>
  </div>

  <div id="toast" class="toast"></div>

<script>
const COLORS = {
  full_success: "#16a34a", right_grasp_fail: "#db2777", bin_drop_fail: "#0891b2",
  slipped: "#ea580c", missed_pick: "#dc2626", did_not_pick: "#9333ea"
};
function toast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg; t.style.display = "block";
  clearTimeout(window._tt); window._tt = setTimeout(() => t.style.display = "none", 2400);
}
async function post(url, body={}) {
  const r = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const j = await r.json();
  if (j.msg) toast(j.msg);
  refresh();
}
function labelEp(label) { post("/api/label", {label}); }
function toggleRec() { post("/api/toggle"); }
function markEvent(tag) { post("/api/mark", {tag}); }
function discardEp() { post("/api/discard"); }

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  if (e.code === "Space") { e.preventDefault(); toggleRec(); }
  else if (e.key === "1") labelEp("full_success");
  else if (e.key === "2") labelEp("right_grasp_fail");
  else if (e.key === "3") labelEp("bin_drop_fail");
  else if (e.key === "4") labelEp("slipped");
  else if (e.key === "5") labelEp("missed_pick");
  else if (e.key === "6") labelEp("did_not_pick");
  else if (e.key.toLowerCase() === "l") markEvent("left_picked");
  else if (e.key.toLowerCase() === "r") markEvent("right_grasped");
  else if (e.key.toLowerCase() === "m") markEvent("slip_moment");
  else if (e.key.toLowerCase() === "d") discardEp();
});

async function refresh() {
  try {
    const r = await fetch("/api/status");
    const s = await r.json();
    const badge = document.getElementById("modeBadge");
    const tbtn = document.getElementById("toggleBtn");
    if (s.recording) {
      badge.className = "badge rec";
      badge.textContent = `● RECORDING EP #${s.ep_num} (${s.ep_dur.toFixed(1)}s)`;
      tbtn.className = "b-toggle-pause";
      tbtn.textContent = "[SPACE] PAUSE RECORDING (HUMAN RESET)";
    } else {
      badge.className = "badge paused";
      badge.textContent = "⏸ PAUSED — RESET PARCEL & PRESS SPACE";
      tbtn.className = "b-toggle-rec";
      tbtn.textContent = `[SPACE] START RECORDING EP #${s.ep_num}`;
    }
    document.getElementById("sEp").textContent = "#" + s.ep_num;
    document.getElementById("sDur").textContent = s.ep_dur.toFixed(1) + " s";
    document.getElementById("sRho").textContent = s.rho.toFixed(2) + "x";
    document.getElementById("sVla").textContent = s.vla_ms.toFixed(0) + " ms";
    document.getElementById("sGrip").textContent = `${s.lg_mm.toFixed(1)} / ${s.rg_mm.toFixed(1)} mm`;
    document.getElementById("sFlags").textContent = (s.flags || "ok") + (s.save_q > 0 ? ` (saving ${s.save_q})` : "");
    for (const k of ["full_success", "right_grasp_fail", "bin_drop_fail", "slipped", "missed_pick", "did_not_pick"]) {
      document.getElementById("c_" + k).textContent = s.counts[k] || 0;
    }
    const rate = s.total_saved > 0 ? (100 * (s.counts.full_success || 0) / s.total_saved).toFixed(0) : "0";
    document.getElementById("sRate").textContent = rate + "%";
    const tb = document.getElementById("epTable");
    if (s.recent.length > 0) {
      tb.innerHTML = s.recent.map(e => `<tr>
        <td>#${e.episode_id}</td>
        <td><span class="pill" style="background:${COLORS[e.label]||'#334155'}">${e.label}</span></td>
        <td>${e.duration_s.toFixed(1)}s</td>
        <td>${e.n_video_frames}</td>
        <td>${(e.events||[]).length}</td>
      </tr>`).join("");
    }
  } catch (err) {}
}

// Refresh camera frames smoothly at ~6 Hz without blocking
setInterval(() => {
  const ts = Date.now();
  for (let i = 0; i < 3; i++) {
    const el = document.getElementById("img" + i);
    if (el.complete) el.src = `/cam/${i}?t=${ts}`;
  }
}, 160);
setInterval(refresh, 300);
refresh();
</script>
</body>
</html>
"""


def _local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def _encode_jpegs_to_mp4(jpegs: list[bytes], out_path: Path, fps: int = 15):
    """Decode compressed JPEGs and write clean H.264/MPEG4 mp4 via PyAV (fallback: jpg dir)."""
    if not jpegs:
        return
    try:
        import av
        from PIL import Image

        first = np.asarray(Image.open(io.BytesIO(jpegs[0])).convert("RGB"))
        h, w = first.shape[:2]
        container = av.open(str(out_path), mode="w")
        try:
            stream = container.add_stream("libx264", rate=fps)
            stream.options = {"crf": "23", "preset": "ultrafast"}
        except Exception:
            stream = container.add_stream("mpeg4", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        for jb in jpegs:
            arr = np.asarray(Image.open(io.BytesIO(jb)).convert("RGB"))
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
        container.close()
    except Exception:
        # Fallback: save raw JPEGs directly (zero data loss)
        jdir = out_path.with_suffix("")
        jdir.mkdir(parents=True, exist_ok=True)
        for i, jb in enumerate(jpegs):
            (jdir / f"{i:05d}.jpg").write_bytes(jb)


class LiveLabelRecorder:
    """Non-blocking episode recorder + live Web UI for continuous real-robot inference."""

    def __init__(self, out_dir: Path, port: int = 8765, video_stride: int = 2, meta: dict | None = None,
                 start_recording: bool = True, open_browser: bool = True):
        self.root = Path(out_dir) / "rlt_episodes"
        self.root.mkdir(parents=True, exist_ok=True)
        self.port = int(port)
        self.video_stride = max(1, int(video_stride))  # 2 @ 30 Hz -> 15 Hz video
        self.meta = dict(meta or {})

        self._lock = threading.Lock()
        self.recording = bool(start_recording)
        # Auto-continue episode numbering if resuming in the same --out directory (never overwrite!)
        existing_ids = []
        for d in self.root.glob("ep_*"):
            parts = d.name.split("_")
            if len(parts) >= 2 and parts[1].isdigit():
                existing_ids.append(int(parts[1]))
        self.ep_num = (max(existing_ids) + 1) if existing_ids else 1
        self._buf = self._new_buf()
        self._latest_jpegs = [b"", b"", b""]
        self._telemetry = dict(rho=1.0, vla_ms=0.0, lg_mm=0.0, rg_mm=0.0, flags="")
        self.counts = {k: 0 for k in LABELS}
        self.recent: list[dict] = []
        # Restore prior session counts/recent if session_summary.json exists
        sum_p = self.root / "session_summary.json"
        if sum_p.exists():
            try:
                old = json.loads(sum_p.read_text())
                for k in self.counts:
                    self.counts[k] = int(old.get("counts", {}).get(k, 0))
                self.recent = list(old.get("episodes", []))
            except Exception:
                pass
        self._save_q: queue.Queue = queue.Queue()
        self._stop = False

        # Background saver thread so disk/video encoding NEVER blocks the 30 Hz robot loop
        self._saver = threading.Thread(target=self._save_worker, daemon=True)
        self._saver.start()

        # Start HTTP server
        rec = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass  # keep robot terminal clean

            def _json(self, obj, code=HTTPStatus.OK):
                data = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                path = self.path.split("?")[0]
                if path == "/" or path == "/index.html":
                    body = HTML_PAGE.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == "/api/status":
                    self._json(rec.status())
                elif path.startswith("/cam/"):
                    try:
                        idx = int(path.split("/")[-1])
                        jb = rec.latest_jpeg(idx)
                    except Exception:
                        jb = b""
                    if not jb:
                        self.send_response(HTTPStatus.NO_CONTENT)
                        self.end_headers()
                        return
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(jb)))
                    self.end_headers()
                    self.wfile.write(jb)
                else:
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    body = json.loads(raw.decode("utf-8"))
                except Exception:
                    body = {}
                if self.path == "/api/label":
                    self._json(rec.finish_episode(str(body.get("label", "slipped"))))
                elif self.path == "/api/toggle":
                    self._json(rec.toggle_recording())
                elif self.path == "/api/mark":
                    self._json(rec.mark_event(str(body.get("tag", "slip_moment"))))
                elif self.path == "/api/discard":
                    self._json(rec.discard_episode())
                else:
                    self._json({"ok": False, "msg": "unknown endpoint"}, HTTPStatus.NOT_FOUND)

        self._httpd = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        self._http_thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._http_thread.start()

        url_local = f"http://localhost:{self.port}"
        url_lan = f"http://{_local_ip()}:{self.port}"
        print(f"[label-ui] Live Labeling UI running -> {url_local}  (or from laptop/phone: {url_lan})", flush=True)
        if open_browser:
            try:
                webbrowser.open(url_local)
            except Exception:
                pass

    def _new_buf(self):
        return dict(t=[], state=[], cmd=[], rho=[], flags=[], frame_idx=[],
                    jpegs=[[], [], []], events=[], t_start=None, tick=0)

    def push(self, t_sec: float, q: np.ndarray, cmd: np.ndarray, rho: float, flags: list[str],
             vla_ms: float, jpeg_b64_or_bytes: list):
        """Called every 30 Hz control tick. O(1) non-blocking."""
        jbs = []
        items = [jpeg_b64_or_bytes[i] for i in range(3)] if isinstance(jpeg_b64_or_bytes, dict) else list(jpeg_b64_or_bytes)
        for item in items:
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                # ros2_bridge.py format: ("compressed", <jpeg_bytes>) or ("raw", h, w, enc, <raw_bytes>)
                if item[0] == "compressed":
                    raw = item[1]
                    jbs.append(bytes(raw) if isinstance(raw, (bytes, bytearray, memoryview)) else base64.b64decode(raw))
                else:
                    try:
                        from PIL import Image
                        _, h, w, enc, raw = item
                        arr = np.frombuffer(raw, np.uint8).reshape(int(h), int(w), -1)[:, :, :3]
                        if str(enc).lower().startswith("bgr"):
                            arr = arr[:, :, ::-1]
                        buf = io.BytesIO()
                        Image.fromarray(arr).save(buf, format="JPEG", quality=80)
                        jbs.append(buf.getvalue())
                    except Exception:
                        jbs.append(b"")
            elif isinstance(item, (bytes, bytearray, memoryview)):
                jbs.append(bytes(item))
            elif isinstance(item, str):
                jbs.append(base64.b64decode(item))
            else:
                jbs.append(b"")

        with self._lock:
            self._latest_jpegs = jbs
            self._telemetry = dict(
                rho=float(rho),
                vla_ms=float(vla_ms),
                lg_mm=float(abs(q[15]) * 1000.0),
                rg_mm=float(abs(q[7]) * 1000.0),
                flags=",".join(flags),
            )
            if not self.recording:
                return
            b = self._buf
            if b["t_start"] is None:
                b["t_start"] = t_sec
            if b["tick"] % self.video_stride == 0:
                for i in range(3):
                    b["jpegs"][i].append(jbs[i])
            fidx = max(0, len(b["jpegs"][0]) - 1)
            b["t"].append(float(t_sec - b["t_start"]))
            b["state"].append(np.asarray(q, np.float32).copy())
            b["cmd"].append(np.asarray(cmd, np.float32).copy())
            b["rho"].append(float(rho))
            b["flags"].append(",".join(flags))
            b["frame_idx"].append(int(fidx))
            b["tick"] += 1

    def latest_jpeg(self, idx: int) -> bytes:
        with self._lock:
            return self._latest_jpegs[idx] if 0 <= idx < 3 else b""

    def status(self) -> dict:
        with self._lock:
            b = self._buf
            ep_dur = b["t"][-1] if b["t"] else 0.0
            return dict(
                recording=self.recording,
                ep_num=self.ep_num,
                ep_dur=float(ep_dur),
                counts=dict(self.counts),
                total_saved=sum(self.counts.values()),
                recent=list(self.recent[-10:][::-1]),
                save_q=self._save_q.qsize(),
                **self._telemetry,
            )

    def toggle_recording(self) -> dict:
        with self._lock:
            self.recording = not self.recording
            msg = f"Recording Episode #{self.ep_num}" if self.recording else "Paused (human reset — frames ignored)"
        print(f"[label-ui] {msg}", flush=True)
        return {"ok": True, "recording": self.recording, "msg": msg}

    def mark_event(self, tag: str) -> dict:
        with self._lock:
            b = self._buf
            t_rel = b["t"][-1] if b["t"] else 0.0
            b["events"].append({"t": round(float(t_rel), 3), "tick": len(b["t"]), "tag": tag})
        msg = f"Marked '{tag}' at t={t_rel:.1f}s in Ep #{self.ep_num}"
        print(f"[label-ui] {msg}", flush=True)
        return {"ok": True, "msg": msg}

    def discard_episode(self) -> dict:
        with self._lock:
            n = len(self._buf["t"])
            self._buf = self._new_buf()
            self.recording = False
        msg = f"Discarded {n} ticks — paused for reset"
        print(f"[label-ui] {msg}", flush=True)
        return {"ok": True, "msg": msg}

    def finish_episode(self, label: str) -> dict:
        if label not in LABELS:
            return {"ok": False, "msg": f"Unknown label: {label}"}
        info = LABELS[label]
        with self._lock:
            b = self._buf
            if len(b["t"]) < 5:
                self._buf = self._new_buf()
                if info["auto_pause"]:
                    self.recording = False
                return {"ok": False, "msg": "Episode too short (<5 ticks) — nothing saved"}
            ep_id = self.ep_num
            self.ep_num += 1
            self._buf = self._new_buf()
            self.counts[label] += 1
            if info["auto_pause"]:
                self.recording = False  # auto-pause so human can place parcel back on belt!
            ep_meta = dict(
                episode_id=ep_id,
                label=label,
                full_success=int(info["success"]),
                success=int(info["success"]),
                reward=float(info["reward"]),
                stage_reached=str(info["stage"]),
                duration_s=round(float(b["t"][-1]), 3),
                ticks=len(b["t"]),
                n_video_frames=len(b["jpegs"][0]),
                events=list(b["events"]),
                saved_at=datetime.now().isoformat(timespec="seconds"),
                **self.meta,
            )
            self.recent.append(ep_meta)
        self._save_q.put((ep_id, label, b, ep_meta))
        extra = " — PAUSED for parcel reset (press Space when ready)" if info["auto_pause"] else " — continuing next ep!"
        msg = f"Saved Ep #{ep_id} [{label.upper()}, {ep_meta['duration_s']:.1f}s]{extra}"
        print(f"[label-ui] {msg}", flush=True)
        return {"ok": True, "episode_id": ep_id, "msg": msg}

    def _save_worker(self):
        fps = max(1, round(30 / self.video_stride))
        while not self._stop or not self._save_q.empty():
            try:
                ep_id, label, b, ep_meta = self._save_q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                ep_dir = self.root / f"ep_{ep_id:04d}_{label}"
                ep_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    ep_dir / "data.npz",
                    t=np.asarray(b["t"], np.float64),
                    state=np.asarray(b["state"], np.float32),
                    cmd=np.asarray(b["cmd"], np.float32),
                    rho=np.asarray(b["rho"], np.float64),
                    flags=np.asarray(b["flags"]),
                    frame_idx=np.asarray(b["frame_idx"], np.int32),
                )
                for i, cam in enumerate(CAMS):
                    _encode_jpegs_to_mp4(b["jpegs"][i], ep_dir / f"{cam}.mp4", fps=fps)
                (ep_dir / "meta.json").write_text(json.dumps(ep_meta, indent=2) + "\n")
                # Update session summary
                summary = dict(
                    counts=dict(self.counts),
                    total_saved=sum(self.counts.values()),
                    episodes=self.recent,
                )
                (self.root / "session_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            except Exception as e:
                print(f"[label-ui] ERROR saving ep {ep_id}: {e}", flush=True)
            finally:
                self._save_q.task_done()

    def close(self):
        self._stop = True
        self._save_q.join()
        try:
            self._httpd.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    import argparse
    from PIL import Image, ImageDraw

    ap = argparse.ArgumentParser(description="Standalone smoke test / demo of Daksha Live Labeling UI")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out", default="/tmp/daksha_label_ui_demo")
    ap.add_argument("--seconds", type=float, default=15.0)
    args = ap.parse_args()

    rec = LiveLabelRecorder(Path(args.out), port=args.port, open_browser=False, meta={"mode": "demo"})
    t0 = time.perf_counter()
    try:
        for step in range(int(args.seconds * 30)):
            jbs = []
            for ci, cname in enumerate(CAMS):
                img = Image.new("RGB", (320, 240), (20 + ci * 20, 35, 55))
                d = ImageDraw.Draw(img)
                d.text((14, 14), f"{cname}  step={step}", fill=(255, 255, 255))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=75)
                jbs.append(buf.getvalue())
            q = np.zeros(16, np.float32); q[7] = 0.032; q[15] = -0.028
            rec.push(time.perf_counter() - t0, q, q, 1.15, [], 112.0, jbs)
            time.sleep(1.0 / 30.0)
    except KeyboardInterrupt:
        pass
    finally:
        rec.close()
