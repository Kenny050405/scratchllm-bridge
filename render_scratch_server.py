"""
ScratchLLM Free 24/7 Cloud Bridge (Render Free / Koyeb Free / Local PC)
=======================================================================
No paid PythonAnywhere account needed!
Deploys for $0/month as a Web Service on Render Free (750 hrs/mo) or Koyeb Free
(no sleep!), serving a fast `/health` endpoint on $PORT while running the
encrypted dual-pipe Scratch 3.0 Cloud bridge in a background daemon thread.

Target Shared Project:
    https://scratch.mit.edu/projects/1454556046/  (default SCRATCH_PROJECT_ID)

Required files in your GitHub repo (or local folder):
  1. flagship_scratch_llm.py   (38-API orchestrator, strict 50+ RPD audit)
  2. render_scratch_server.py  (THIS file — Flask /health + Scratch Cloud daemon)
  3. requirements.txt          (google-genai, scratchattach, ddgs, flask, gunicorn)
  4. render.yaml               (optional Render one-click Blueprint)

IMPORTANT — Render Free Start Command (MUST use 1 worker so only 1 cloud bridge runs!):
    gunicorn --workers 1 --threads 4 --bind 0.0.0.0:$PORT render_scratch_server:app

Keep Render Free awake 24/7 for $0:
  Deploy `cloudflare_keepalive_worker.js` to your free Cloudflare Workers account
  with a Cron Trigger (`*/10 * * * *`) pinging `https://<your-app>.onrender.com/health`.
  (Or deploy on Koyeb Free Hobby, which never sleeps!)

Protocol matched 100% byte-for-byte with `ScratchLLM.sb3` v2:
  - 95-char case-sensitive codec (01..95) + rolling session-seeded cipher
  - Mod-97 weighted integrity checksum verified on BOTH Scratch and Python sides
  - Dual-pipe cloud streaming (REQ_0/REQ_1 -> RES_0/RES_1) + ACK retransmission
  - Live 18-digit TELEMETRY heartbeat every 10 seconds
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from typing import Any, Optional

from flagship_scratch_llm import (
    DEFAULT_SCRATCH_PROJECT_ID,
    FlagshipOrchestrator,
    MODELS,
    load_dotenv_file,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("scratchllm_bridge")


# ---------------------------------------------------------------------------
# Exact Matching 95-Char Case-Sensitive Rolling Cipher + Mod-97 Checksum Codec
# (100% identical to `CodecEngine` inside `ScratchLLM.sb3`)
# ---------------------------------------------------------------------------
class ScratchCipherCodec:
    # Exact 95-char table: 1=space, 2..27=a-z, 28..53=A-Z, 54..63=0-9, 64..95=32 symbols
    ALPHABET = (
        " "
        "abcdefghijklmnopqrstuvwxyz"
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "0123456789"
        ".,!?'-:;()[]{}/+-=*_@#%&\"<>\\|~^$"
    )
    assert len(ALPHABET) == 95, f"Alphabet must be 95 chars, got {len(ALPHABET)}"

    CHAR_TO_IDX = {ch: idx + 1 for idx, ch in enumerate(ALPHABET)}
    IDX_TO_CHAR = {idx + 1: ch for idx, ch in enumerate(ALPHABET)}

    MODE_MAP = {
        "01": "auto",
        "02": "chat",
        "03": "fast",
        "04": "code",
        "05": "hard",
        "06": "long_horizon",
    }

    STATUS_ROUTING = "01"
    STATUS_SEARCHING = "02"
    STATUS_ANTIGRAVITY = "03"
    STATUS_DATA = "10"
    STATUS_ERROR = "99"

    @staticmethod
    def cipher_key(session_id: int) -> int:
        return (int(session_id) % 89) + 7

    @classmethod
    def mod97_checksum(cls, encoded_digits: str) -> str:
        """Weighted Mod-97 checksum matching Scratch `CodecEngine` exactly."""
        total = 0
        pos = 0
        for i in range(0, len(encoded_digits) - 1, 2):
            val = int(encoded_digits[i : i + 2])
            if val == 0:
                break
            pos += 1
            total += val * ((pos % 13) + 1)
        return f"{total % 97:02d}"

    @classmethod
    def encode_payload(cls, text: str, session_id: int) -> tuple[str, str]:
        """Encode plain text into rolling-ciphered 2-digit symbols + 2-digit Mod-97 checksum."""
        key = cls.cipher_key(session_id)
        out: list[str] = []
        for pos, ch in enumerate(text, start=1):
            idx = cls.CHAR_TO_IDX.get(ch, 1)  # unknown chars -> space (1)
            v = idx - 1
            c_val = ((v + key + pos * 3) % 95) + 1
            out.append(f"{c_val:02d}")
        digits = "".join(out)
        return digits, cls.mod97_checksum(digits)

    @classmethod
    def decode_payload(cls, digits: str, session_id: int, expected_chk: str) -> tuple[bool, str]:
        """Verify Mod-97 checksum and reverse the rolling session cipher."""
        clean = re.sub(r"\D", "", digits)
        if len(clean) % 2 != 0:
            clean = clean[:-1]
        actual_chk = cls.mod97_checksum(clean)
        if actual_chk != expected_chk:
            return False, ""
        key = cls.cipher_key(session_id)
        chars: list[str] = []
        pos = 0
        for i in range(0, len(clean) - 1, 2):
            c_val = int(clean[i : i + 2])
            if c_val == 0:
                break
            pos += 1
            orig_v = (c_val - 1 - key - pos * 3) % 95
            chars.append(cls.IDX_TO_CHAR.get(orig_v + 1, " "))
        return True, "".join(chars)

    @classmethod
    def parse_request_packet(cls, raw_digits: str) -> Optional[dict[str, Any]]:
        """Parse 12-digit REQ header: [SID:4][MODE:2][IDX:2][TOT:2][CHK:2][PAYLOAD]"""
        s = re.sub(r"\D", "", str(raw_digits or ""))
        if len(s) < 12:
            return None
        sid = int(s[0:4])
        mode_code = s[4:6]
        idx = int(s[6:8])
        total = int(s[8:10])
        chk = s[10:12]
        payload = s[12:]
        ok, text = cls.decode_payload(payload, sid, chk)
        return {
            "session_id": sid,
            "mode_code": mode_code,
            "mode": cls.MODE_MAP.get(mode_code, "auto"),
            "chunk_idx": idx,
            "total_chunks": total,
            "checksum_ok": ok,
            "text": text,
        }

    @classmethod
    def build_response_packets(
        cls,
        session_id: int,
        text: str,
        model_badge: str = "01",
        status_code: str = STATUS_DATA,
        max_chars_per_chunk: int = 118,
    ) -> list[str]:
        """
        Build Scratch-safe <=256-digit RES packets:
        [SID:4][STAT:2][MODEL:2][IDX:2][TOT:2][CHK:2][CIPHER_PAYLOAD:<=236]
        """
        chunks = [text[i : i + max_chars_per_chunk] for i in range(0, len(text), max_chars_per_chunk)][:99] or [" "]
        tot = len(chunks)
        packets: list[str] = []
        for idx, piece in enumerate(chunks, start=1):
            payload, chk = cls.encode_payload(piece, session_id)
            pkt = f"{session_id:04d}{status_code}{model_badge}{idx:02d}{tot:02d}{chk}{payload}"
            assert len(pkt) <= 256, f"Packet exceeded 256 digits ({len(pkt)})"
            packets.append(pkt)
        return packets

    @staticmethod
    def model_to_badge(final_model: str) -> str:
        low = final_model.lower()
        if "gemma-4-31b" in low:
            return "01"
        if "gemma-4-26b" in low:
            return "02"
        if "3.5-flash-lite" in low:
            return "03"
        if "3.1-flash-lite" in low:
            return "04"
        if "antigravity" in low:
            return "05"
        if "groq" in low:
            return "06"
        if "openrouter" in low:
            return "07"
        if "cloudflare" in low:
            return "08"
        if "openai" in low or "gpt-" in low:
            return "09"
        if "z_ai" in low or "opencode" in low or "kilo" in low:
            return "10"
        if "blocked" in low:
            return "11"
        return "12"


# ---------------------------------------------------------------------------
# 24/7 ScratchLLM Cloud Bridge Server (Background Thread + Auto-Reconnect)
# ---------------------------------------------------------------------------
class ScratchLLMCloudServer:
    def __init__(self, orchestrator: FlagshipOrchestrator) -> None:
        self.orch = orchestrator
        self.project_id = os.getenv("SCRATCH_PROJECT_ID", DEFAULT_SCRATCH_PROJECT_ID).strip() or DEFAULT_SCRATCH_PROJECT_ID
        self.cloud_backend = os.getenv("CLOUD_BACKEND", "scratch").strip().lower()
        self.cloud: Any = None
        self.connected = False
        self.connect_stage = "idle"
        self.last_error = ""
        self.started_at = time.time()
        self.total_prompts_handled = 0
        self._last_req0 = ""
        self._last_req1 = ""
        self._heartbeat_tick = 0
        self._last_latency_ms = 0
        self._pending_parts: dict[int, dict[int, str]] = {}
        self._running = False

    def _connect_cloud(self) -> Any:
        import warnings
        import scratchattach as sa  # type: ignore

        warn_cls = getattr(sa, "LoginDataWarning", None)
        if warn_cls is not None:
            warnings.filterwarnings("ignore", category=warn_cls)

        if self.cloud_backend == "turbowarp":
            self.connect_stage = "connecting_turbowarp"
            log.info("Connecting to TurboWarp Cloud for project %s...", self.project_id)
            return sa.get_tw_cloud(self.project_id)

        session_id = os.getenv("SCRATCH_SESSION_ID", "").strip()
        username = os.getenv("SCRATCH_USERNAME", "").strip()
        if not session_id or not username:
            self.connect_stage = "missing_credentials"
            raise RuntimeError("Missing SCRATCH_SESSION_ID or SCRATCH_USERNAME environment variable.")
        self.connect_stage = "logging_in"
        log.info("Connecting to Scratch Cloud for project %s as %s...", self.project_id, username)
        session = sa.login_by_id(session_id, username=username)
        self.connect_stage = "connecting_cloud"
        return session.connect_cloud(self.project_id)

    def _safe_set_cloud(self, name: str, value: str) -> None:
        """Set Scratch cloud variable cleanly (respecting Scratch's ~0.12s cloud throttle)."""
        if self.cloud is None:
            return
        digits = re.sub(r"\D", "", str(value))[:256] or "0"
        try:
            self.cloud.set_var(name, digits)
            time.sleep(0.14)
        except Exception as exc:
            log.warning("Cloud set_var(%s) failed: %s", name, exc)
            raise

    def _safe_get_cloud(self, name: str) -> str:
        if self.cloud is None:
            return ""
        try:
            val = self.cloud.get_var(name)
            return str(val or "")
        except Exception:
            return ""

    def _publish_telemetry(self) -> None:
        self._heartbeat_tick = (self._heartbeat_tick + 1) % 9999
        g31_left = max(0, MODELS["gemma_31b"].rpd - self.orch.quota.daily_count("gemma_31b"))
        d2_left = max(0, MODELS["decision_2"].rpd - self.orch.quota.daily_count("decision_2"))
        lat = min(9999, max(0, self._last_latency_ms))
        pkt = f"{self._heartbeat_tick:04d}{g31_left:05d}{d2_left:05d}{lat:04d}"
        self._safe_set_cloud("TELEMETRY", pkt)

    def _stream_packets_with_ack(self, session_id: int, packets: list[str]) -> None:
        """
        Streams encoded packets over RES_0 and RES_1 alternating for throughput,
        listening to Scratch's ACK variable for Mod-97 confirmation or resend!
        """
        total = len(packets)
        idx = 1
        retries = 0
        while idx <= total:
            pipe = "RES_0" if (idx % 2 == 1) else "RES_1"
            self._safe_set_cloud(pipe, packets[idx - 1])
            log.info("[SID %04d] Sent chunk %d/%d on %s (%d digits)", session_id, idx, total, pipe, len(packets[idx - 1]))

            if idx == total:
                break

            acked = False
            retry_requested = False
            deadline = time.time() + 4.5
            while time.time() < deadline:
                ack_raw = re.sub(r"\D", "", self._safe_get_cloud("ACK"))
                if len(ack_raw) >= 8 and int(ack_raw[0:4]) == session_id:
                    ack_idx = int(ack_raw[4:6])
                    retry_flag = int(ack_raw[6:8])
                    if ack_idx == idx:
                        if retry_flag == 1 and retries < 2:
                            log.warning("[SID %04d] Mod-97 retry requested for chunk %d", session_id, idx)
                            retries += 1
                            retry_requested = True
                            break
                        acked = True
                        break
                time.sleep(0.18)

            if retry_requested:
                continue
            if acked or time.time() >= deadline:
                idx += 1
                retries = 0

    def handle_decoded_prompt(self, session_id: int, mode: str, prompt_text: str) -> None:
        log.info("[SID %04d] Prompt (%s): %s", session_id, mode, prompt_text[:100])
        self.total_prompts_handled += 1

        # Immediate routing pulse on Scratch HUD
        self._safe_set_cloud(
            "RES_0",
            ScratchCipherCodec.build_response_packets(
                session_id, "Routing request...", model_badge="01", status_code=ScratchCipherCodec.STATUS_ROUTING
            )[0],
        )

        def on_status(msg: str) -> None:
            st = ScratchCipherCodec.STATUS_SEARCHING
            if "antigravity" in msg.lower():
                st = ScratchCipherCodec.STATUS_ANTIGRAVITY
            pkt = ScratchCipherCodec.build_response_packets(
                session_id, msg[:80], model_badge="05" if st == "03" else "01", status_code=st
            )[0]
            try:
                self._safe_set_cloud("RES_0", pkt)
            except Exception:
                pass

        try:
            res = self.orch.handle(
                prompt_text,
                user_id=f"scratch_{session_id}",
                on_status=on_status,
                forced_mode=None if mode == "auto" else mode,
            )
            self._last_latency_ms = res.latency_ms
            badge = ScratchCipherCodec.model_to_badge(res.final_model)
            packets = ScratchCipherCodec.build_response_packets(
                session_id=session_id,
                text=res.scratch_reply,
                model_badge=badge,
                status_code=ScratchCipherCodec.STATUS_DATA,
            )
            self._stream_packets_with_ack(session_id, packets)
            log.info(
                "[SID %04d] Completed via %s (%dms, %d packets, tool=%s)",
                session_id,
                res.final_model,
                res.latency_ms,
                len(packets),
                res.specialist_used,
            )
        except Exception as exc:
            log.exception("[SID %04d] Processing error: %s", session_id, exc)
            err_pkt = ScratchCipherCodec.build_response_packets(
                session_id, f"Bridge error: {str(exc)[:90]}", model_badge="12", status_code=ScratchCipherCodec.STATUS_ERROR
            )[0]
            try:
                self._safe_set_cloud("RES_0", err_pkt)
            except Exception:
                pass

    def _poll_once(self) -> None:
        req0 = self._safe_get_cloud("REQ_0")
        req1 = self._safe_get_cloud("REQ_1")

        for tag, raw, prev in (("REQ_0", req0, self._last_req0), ("REQ_1", req1, self._last_req1)):
            if not raw or raw == prev or raw == "0":
                continue
            if tag == "REQ_0":
                self._last_req0 = raw
            else:
                self._last_req1 = raw

            parsed = ScratchCipherCodec.parse_request_packet(raw)
            if not parsed:
                continue
            if not parsed["checksum_ok"]:
                log.warning("Dropped corrupted %s packet (Mod-97 checksum mismatch).", tag)
                continue

            sid = parsed["session_id"]
            bucket = self._pending_parts.setdefault(sid, {})
            bucket[parsed["chunk_idx"]] = parsed["text"]

            if len(bucket) >= parsed["total_chunks"]:
                full_prompt = "".join(bucket[i] for i in sorted(bucket))
                del self._pending_parts[sid]
                self.handle_decoded_prompt(sid, parsed["mode"], full_prompt)

    def run_forever(self) -> None:
        self._running = True
        last_hb = 0.0
        while self._running:
            try:
                if self.cloud is None:
                    self.cloud = self._connect_cloud()
                    self.connect_stage = "syncing_vars"
                    self._last_req0 = self._safe_get_cloud("REQ_0")
                    self._last_req1 = self._safe_get_cloud("REQ_1")
                    self.connected = True
                    self.connect_stage = "online"
                    self.last_error = ""
                    log.info("ScratchLLM 24/7 Cloud Bridge ONLINE for project %s!", self.project_id)

                self._poll_once()
                if time.time() - last_hb >= 10.0:
                    self._publish_telemetry()
                    last_hb = time.time()
                time.sleep(0.35)
            except KeyboardInterrupt:
                log.info("Shutting down cleanly.")
                self._running = False
            except Exception as exc:
                self.connected = False
                self.connect_stage = "retrying"
                self.cloud = None
                self.last_error = str(exc)[:140]
                log.warning("Cloud loop error (%s); retrying in 8s...", exc)
                time.sleep(8.0)

    def health_summary(self) -> dict[str, Any]:
        return {
            "ok": True,
            "service": "ScratchLLM Free 24/7 Cloud Bridge",
            "project_id": self.project_id,
            "project_url": f"https://scratch.mit.edu/projects/{self.project_id}/",
            "cloud_backend": self.cloud_backend,
            "bridge_connected": self.connected,
            "connect_stage": self.connect_stage,
            "thread_alive": bool(_THREAD is not None and _THREAD.is_alive()),
            "worker_pid": os.getpid(),
            "heartbeat_tick": self._heartbeat_tick,
            "prompts_handled": self.total_prompts_handled,
            "last_latency_ms": self._last_latency_ms,
            "uptime_s": int(time.time() - self.started_at),
            "last_error": self.last_error,
        }


# ---------------------------------------------------------------------------
# Singleton Background Starter + Flask App (Render Free / Koyeb Free / Gunicorn)
# ---------------------------------------------------------------------------
_BOOT_LOCK = threading.Lock()
_ORCH: Optional[FlagshipOrchestrator] = None
_BRIDGE: Optional[ScratchLLMCloudServer] = None
_THREAD: Optional[threading.Thread] = None
_STARTED_PID: Optional[int] = None


def ensure_bridge_started(start_thread: bool = True) -> tuple[FlagshipOrchestrator, ScratchLLMCloudServer]:
    global _ORCH, _BRIDGE, _THREAD, _STARTED_PID
    cur_pid = os.getpid()
    with _BOOT_LOCK:
        # Reset cleanly if Gunicorn forked a new worker process after import
        if _ORCH is None or (_STARTED_PID is not None and _STARTED_PID != cur_pid):
            load_dotenv_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
            # PUBLIC-SAFE: Local PC Commander is HARD-DISABLED on hosted cloud bridge!
            _ORCH = FlagshipOrchestrator(allow_local_pc=False)
            _BRIDGE = ScratchLLMCloudServer(_ORCH)
            _THREAD = None
            _STARTED_PID = cur_pid
        if start_thread and (_THREAD is None or not _THREAD.is_alive()):
            if os.getenv("DISABLE_CLOUD_THREAD", "0") != "1":
                _STARTED_PID = cur_pid
                _THREAD = threading.Thread(target=_BRIDGE.run_forever, name="scratchllm-cloud", daemon=True)
                _THREAD.start()
        return _ORCH, _BRIDGE  # type: ignore[return-value]


def create_app() -> Any:
    from flask import Flask, Response, jsonify  # type: ignore

    app = Flask(__name__)
    # Initialize objects without pre-fork thread; start/verify thread inside the active worker on first request
    # (Render's own boot health check hits GET / immediately, and before_request keeps it fork-safe even under --preload!)
    ensure_bridge_started(start_thread=False)

    @app.before_request
    def _ensure_worker_bridge() -> None:
        ensure_bridge_started(start_thread=True)

    @app.get("/")
    def index() -> Any:
        _, bridge = ensure_bridge_started(start_thread=True)
        h = bridge.health_summary()
        dot = "#22C55E" if h["bridge_connected"] else "#F59E0B"
        state = "ONLINE" if h["bridge_connected"] else "CONNECTING"
        html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>ScratchLLM Cloud Bridge</title>
<style>
body{{margin:0;font-family:system-ui,-apple-system,sans-serif;background:#070B16;color:#F8FAFC;display:flex;align-items:center;justify-content:center;min-height:100vh}}
.card{{background:#0F172A;border:1px solid #1E293B;border-radius:16px;padding:28px 32px;max-width:520px;width:92%;box-shadow:0 20px 50px rgba(0,0,0,.45)}}
.badge{{display:inline-flex;align-items:center;gap:8px;padding:4px 12px;border-radius:999px;background:#1E293B;font-size:12px;font-weight:700}}
.dot{{width:9px;height:9px;border-radius:50%;background:{dot}}}
h1{{margin:14px 0 6px;font-size:24px}} p{{color:#94A3B8;font-size:14px;line-height:1.5}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:18px}}
.kv{{background:#0B1222;border:1px solid #1E293B;border-radius:10px;padding:10px 12px}}
.k{{font-size:11px;color:#64748B;text-transform:uppercase;letter-spacing:.06em}} .v{{font-size:16px;font-weight:700;margin-top:3px;color:#38BDF8}}
a{{color:#60A5FA;text-decoration:none}}
</style></head><body><div class="card">
<span class="badge"><span class="dot"></span>{state} · 50+ RPD MESH</span>
<h1>ScratchLLM Cloud Bridge</h1>
<p>Encrypted dual-pipe Mod-97 bridge for <a href="{h['project_url']}" target="_blank">Scratch Project #{h['project_id']}</a>.</p>
<div class="grid">
  <div class="kv"><div class="k">Heartbeat Tick</div><div class="v">#{h['heartbeat_tick']:04d}</div></div>
  <div class="kv"><div class="k">Prompts Served</div><div class="v">{h['prompts_handled']}</div></div>
  <div class="kv"><div class="k">Last Latency</div><div class="v">{h['last_latency_ms']} ms</div></div>
  <div class="kv"><div class="k">Uptime</div><div class="v">{h['uptime_s']} s</div></div>
</div>
<p style="margin-top:16px;font-size:12px">Endpoints: <a href="/health">/health</a> · <a href="/status">/status</a></p>
</div></body></html>"""
        return Response(html, mimetype="text/html")

    @app.get("/health")
    def health() -> Any:
        _, bridge = ensure_bridge_started(start_thread=True)
        return jsonify(bridge.health_summary())

    @app.get("/status")
    def status() -> Any:
        orch, bridge = ensure_bridge_started(start_thread=True)
        return jsonify({
            "bridge": bridge.health_summary(),
            "orchestrator": orch.full_status(),
        })

    return app


# Export WSGI `app` directly for Gunicorn (`gunicorn --workers 1 --threads 4 --bind 0.0.0.0:$PORT render_scratch_server:app`)
try:
    import flask as _flask_check  # noqa: F401
    app = create_app()
except ImportError:
    app = None


if __name__ == "__main__":
    port = int(os.getenv("PORT", "10000"))
    if app is not None:
        log.info("Starting ScratchLLM Web + Cloud Bridge on http://0.0.0.0:%d", port)
        app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)
    else:
        _, bridge = ensure_bridge_started()
        bridge.run_forever()
