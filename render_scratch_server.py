"""
ScratchLLM Free 24/7 Cloud Bridge (Render Free / Koyeb Free / Local PC)
=======================================================================
No paid PythonAnywhere account needed!
Deploys for $0/month as a Web Service on Render Free (750 hrs/mo) or Koyeb Free,
serving `/health` + a built-in Direct Cloud WebSocket server (`/cloud`) on $PORT
while optionally bridging Scratch Cloud or TurboWarp Cloud in a background thread.

Target Shared Project:
    https://scratch.mit.edu/projects/1454556046/  (default SCRATCH_PROJECT_ID)

Direct Zero-Drop TurboWarp Launch URL (recommended — bypasses Scratch & shared cloud limits!):
    https://turbowarp.org/1454556046?cloud_host=wss://<your-render-app>.onrender.com/cloud

Supported CLOUD_BACKEND values:
  - `direct`    : Built-in Render WebSocket cloud host (`/cloud`) ONLY — fastest, zero cookies!
  - `turbowarp` : TurboWarp public cloud (`wss://clouddata.turbowarp.org` w/ valid User-Agent)
                  + built-in `/cloud` WebSocket host simultaneously.
  - `scratch`   : Scratch official cloud + built-in `/cloud` WebSocket host simultaneously.

Required files in your GitHub repo:
  1. flagship_scratch_llm.py   (38-API orchestrator, strict 50+ RPD audit)
  2. render_scratch_server.py  (THIS file — Flask /health + /cloud WS + Cloud daemon)
  3. requirements.txt          (google-genai, scratchattach, ddgs, flask, flask-sock, simple-websocket, gunicorn)

Render Free Start Command (MUST use 1 worker + --threads so WS & HTTP share one live bridge):
    gunicorn --workers 1 --threads 16 --timeout 120 --bind 0.0.0.0:$PORT render_scratch_server:app

Protocol matched 100% byte-for-byte with `ScratchLLM.sb3` v2:
  - 95-char case-sensitive codec (01..95) + rolling session-seeded cipher
  - Mod-97 weighted integrity checksum verified on BOTH Scratch and Python sides
  - Dual-pipe cloud streaming (REQ_0/REQ_1 -> RES_0/RES_1) + ACK retransmission
  - Live 18-digit TELEMETRY heartbeat (3.5s on Direct WS, 5.5s on external cloud; non-blocking)
"""

from __future__ import annotations

import importlib.metadata
import inspect
import json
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
        # Check external gateway providers first so OpenRouter/Cloudflare/Requesty failovers show their true badge
        if "blocked" in low:
            return "11"
        if "antigravity" in low:
            return "05"
        if low.startswith("xai:") or "grok" in low:
            return "18"
        if low.startswith("cerebras:") or "cerebras" in low:
            return "19"
        if low.startswith("groq:") or "groq" in low:
            return "06"
        if low.startswith("openrouter:") or "openrouter" in low:
            return "07"
        if low.startswith("cloudflare:") or "cloudflare" in low:
            return "08"
        if low.startswith("openai:") or "gpt-" in low:
            return "09"
        if any(p in low for p in ("z_ai:", "opencode:", "kilo:", "kilo_legacy:")):
            return "10"
        if any(low.startswith(p) for p in ("requesty:", "apinext:", "arena_ai:", "free_ai:", "vercel:", "cohere:", "huggingface:")):
            return "12"
        if "gemma-4-31b" in low:
            if "+swarm" in low:
                return "17"
            if "+code" in low:
                return "16"
            if "+math" in low:
                return "15"
            if "+api" in low:
                return "14"
            if "+web" in low:
                return "13"
            return "01"
        if "gemma-4-26b" in low:
            return "02"
        if "3.5-flash-lite" in low:
            return "03"
        if "3.1-flash-lite" in low:
            return "04"
        return "12"


# ---------------------------------------------------------------------------
# Helpers for WebSocket CORS & Package Diagnostics
# ---------------------------------------------------------------------------
def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return ""


def _callable_params(fn: Any) -> set[str]:
    try:
        return set(inspect.signature(fn).parameters.keys())
    except Exception:
        return set()


def _parse_ws_allowed_origins() -> Any:
    raw = os.getenv("WS_ALLOWED_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return "*"
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return items if len(items) != 1 else items[0]


def _build_ws_server_options(server_cls: Any = None) -> dict[str, Any]:
    """
    Build `SOCK_SERVER_OPTIONS` compatible with both legacy `simple-websocket <= 1.1`
    and `simple-websocket >= 1.2.0` / `flask-sock >= 1.0.0` (which enforce same-origin
    CORS by default and reject cross-origin TurboWarp clients unless configured).
    """
    opts: dict[str, Any] = {"ping_interval": 25}
    if server_cls is None:
        try:
            import simple_websocket  # type: ignore

            server_cls = getattr(simple_websocket, "Server", None)
        except Exception:
            server_cls = None

    supported: set[str] = set()
    if server_cls is not None:
        supported |= _callable_params(getattr(server_cls, "accept", None))
        supported |= _callable_params(getattr(server_cls, "__init__", None))

    if "cors_allowed_origins" in supported:
        opts["cors_allowed_origins"] = _parse_ws_allowed_origins()
    if "cors_trust_forwarded_headers" in supported:
        opts["cors_trust_forwarded_headers"] = True
    return opts


# ---------------------------------------------------------------------------
# 24/7 ScratchLLM Cloud Bridge Server
# Supports Direct Built-In WebSocket (/cloud) + TurboWarp Cloud + Scratch Cloud
# ---------------------------------------------------------------------------
class ScratchLLMCloudServer:
    HEARTBEAT_INTERVAL_S = 5.5          # Fast external heartbeat so Scratch NEVER flickers OFFLINE
    DIRECT_HEARTBEAT_INTERVAL_S = 3.5   # Fast Direct WS tick (survives rapid Green Flag restarts)

    def __init__(self, orchestrator: FlagshipOrchestrator) -> None:
        self.orch = orchestrator
        self.project_id = os.getenv("SCRATCH_PROJECT_ID", DEFAULT_SCRATCH_PROJECT_ID).strip() or DEFAULT_SCRATCH_PROJECT_ID
        self.cloud_backend = os.getenv("CLOUD_BACKEND", "scratch").strip().lower()
        self.cloud: Any = None
        self.connected = False
        self.connect_stage = "idle"
        self.last_error = ""
        self.last_prompt_seen = ""
        self.last_prompt_error = ""
        self.last_reply_preview = ""
        self.last_req_ts = 0.0
        self.started_at = time.time()
        self.total_prompts_handled = 0
        self.scratch_new_scratcher: Optional[bool] = None
        self.direct_ws_enabled = False
        self.direct_ws_options: dict[str, Any] = {}
        self._events_handler: Any = None
        self._events_active = False
        self._events_error = ""
        self._last_req0 = ""
        self._last_req1 = ""
        self._recent_packets: dict[tuple[str, str], float] = {}
        self._heartbeat_tick = 0
        self._last_telemetry_sent = ""
        self._last_latency_ms = 0
        self._pending_parts: dict[tuple[str, int], dict[int, str]] = {}
        self._parts_lock = threading.Lock()
        self._ext_lock = threading.Lock()
        self._hb_lock = threading.Lock()
        self._turn_lock = threading.Lock()
        self._session_turn_gen: dict[tuple[str, int], int] = {}
        self._client_turn_gen: dict[int, int] = {}
        self._running = False

        # Direct built-in TurboWarp-compatible WebSocket cloud server state (`/cloud`)
        self._direct_lock = threading.Lock()
        self._direct_clients: dict[Any, threading.Lock] = {}
        self._direct_total_conns = 0
        self._direct_last_handshake = ""
        self._direct_vars: dict[str, str] = {
            "REQ_0": "0",
            "REQ_1": "0",
            "RES_0": "0",
            "RES_1": "0",
            "ACK": "0",
            "TELEMETRY": "0",
        }

    # --- Direct Built-In Cloud WebSocket Server (`/cloud`) ---
    @staticmethod
    def _clean_var_name(raw_name: str) -> str:
        s = str(raw_name or "").strip()
        if s.startswith("☁"):
            s = s[1:].strip()
        return s

    @staticmethod
    def _format_cloud_name(clean_name: str) -> str:
        clean = ScratchLLMCloudServer._clean_var_name(clean_name)
        return f"☁ {clean}"

    @classmethod
    def _encode_ws_set_frame(cls, clean_name: str, digits: str) -> str:
        # Match TurboWarp cloud-server protocol: compact JSON text frame, no trailing newline
        return json.dumps(
            {"method": "set", "name": cls._format_cloud_name(clean_name), "value": digits},
            ensure_ascii=False,
            separators=(",", ":"),
        )

    def _send_direct_frame(self, ws: Any, lock: threading.Lock, payload: str) -> bool:
        try:
            with lock:
                ws.send(payload)
            return True
        except Exception:
            return False

    def _broadcast_direct_var(self, name: str, digits: str) -> None:
        clean = self._clean_var_name(name)
        frame = self._encode_ws_set_frame(clean, digits)
        with self._direct_lock:
            self._direct_vars[clean] = digits
            clients_snapshot = list(self._direct_clients.items())
        dead: list[Any] = []
        for ws, wlock in clients_snapshot:
            if not self._send_direct_frame(ws, wlock, frame):
                dead.append(ws)
        if dead:
            with self._direct_lock:
                for ws in dead:
                    self._direct_clients.pop(ws, None)

    def handle_direct_ws(self, ws: Any) -> None:
        """
        Serves TurboWarp's native cloud-variable WebSocket protocol at `/cloud`.
        Open: https://turbowarp.org/<project_id>?cloud_host=wss://<your-render-app>.onrender.com/cloud
        (Stay on the Project Page — TurboWarp disables cloud vars when the editor is open!)
        """
        wlock = threading.Lock()
        with self._direct_lock:
            self._direct_clients[ws] = wlock
            self._direct_total_conns += 1
            client_count = len(self._direct_clients)
        log.info("Direct /cloud WS client connected (active=%d, total=%d).", client_count, self._direct_total_conns)
        # Immediately send a fresh TELEMETRY packet on socket connect so Scratch flips ONLINE right away!
        try:
            init_tele = self._build_telemetry_packet()
            self._last_telemetry_sent = init_tele
            with self._direct_lock:
                self._direct_vars["TELEMETRY"] = init_tele
            self._send_direct_frame(ws, wlock, self._encode_ws_set_frame("TELEMETRY", init_tele))
        except Exception:
            pass

        try:
            while True:
                raw = ws.receive()
                if raw is None:
                    break
                for line in str(raw).splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(msg, dict):
                        continue
                    method = str(msg.get("method", "")).lower()

                    if method == "handshake":
                        user = str(msg.get("user", "player"))
                        pid = str(msg.get("project_id", self.project_id))
                        self._direct_last_handshake = f"{user}@{pid}"
                        log.info("Direct /cloud handshake from user=%s project=%s", user, pid)
                        # Always generate a fresh tick on handshake so Scratch flips ONLINE in ~1.5s
                        # even after rapid Stop + Green Flag clicks.
                        fresh_tele = self._build_telemetry_packet()
                        self._last_telemetry_sent = fresh_tele
                        with self._direct_lock:
                            self._direct_vars["TELEMETRY"] = fresh_tele
                        self._send_direct_frame(ws, wlock, self._encode_ws_set_frame("TELEMETRY", fresh_tele))

                    elif method in ("set", "create"):
                        clean_name = self._clean_var_name(str(msg.get("name", "")))
                        digits = re.sub(r"\D", "", str(msg.get("value", "")))[:256] or "0"
                        with self._direct_lock:
                            self._direct_vars[clean_name] = digits
                        if clean_name in ("REQ_0", "REQ_1"):
                            self._ingest_request_packet(clean_name, digits, transport="direct", client_id=id(ws))
        except Exception as exc:
            log.info("Direct /cloud WS closed: %s", exc)
        finally:
            with self._direct_lock:
                self._direct_clients.pop(ws, None)
                remaining = len(self._direct_clients)
            log.info("Direct /cloud WS client disconnected (active=%d).", remaining)

    # --- External Cloud Backend (Scratch / TurboWarp Public Cloud) ---
    def _connect_cloud(self) -> Any:
        import warnings
        import scratchattach as sa  # type: ignore

        warn_cls = getattr(sa, "LoginDataWarning", None)
        if warn_cls is not None:
            warnings.filterwarnings("ignore", category=warn_cls)

        username = os.getenv("SCRATCH_USERNAME", "Kenny050405").strip() or "Kenny050405"

        if self.cloud_backend == "turbowarp":
            self.connect_stage = "connecting_turbowarp"
            contact = os.getenv("TURBOWARP_CONTACT", f"https://scratch.mit.edu/users/{username}").strip()
            purpose = "ScratchLLM 24/7 AI Bridge"
            log.info("Connecting to TurboWarp Cloud for project %s (contact=%s)...", self.project_id, contact)
            try:
                return sa.get_tw_cloud(self.project_id, purpose=purpose, contact=contact)
            except TypeError:
                return sa.get_tw_cloud(self.project_id)

        session_id = os.getenv("SCRATCH_SESSION_ID", "").strip()
        if not session_id or not username:
            self.connect_stage = "missing_credentials"
            raise RuntimeError("Missing SCRATCH_SESSION_ID or SCRATCH_USERNAME environment variable.")
        self.connect_stage = "logging_in"
        log.info("Connecting to Scratch Cloud for project %s as %s...", self.project_id, username)
        session = sa.login_by_id(session_id, username=username)
        self.scratch_new_scratcher = getattr(session, "new_scratcher", None)
        if self.scratch_new_scratcher:
            log.warning("Scratch account %s is marked as New Scratcher (cloud vars restricted)!", username)
        self.connect_stage = "connecting_cloud"
        return session.connect_cloud(self.project_id)

    def _safe_set_cloud(self, name: str, value: str, transport: str = "both") -> None:
        """Set cloud variable on direct WS and/or external Scratch/TurboWarp cloud."""
        digits = re.sub(r"\D", "", str(value))[:256] or "0"
        if transport in ("direct", "both"):
            self._broadcast_direct_var(name, digits)
        if transport in ("external", "both") and self.cloud is not None:
            try:
                with self._ext_lock:
                    self.cloud.set_var(name, digits)
                    time.sleep(0.14)
            except Exception as exc:
                log.warning("External cloud set_var(%s) failed: %s", name, exc)
                raise

    def _read_external_all_vars(self) -> Optional[dict[str, str]]:
        if self.cloud is None:
            return None
        try:
            raw = self.cloud.get_all_vars()
            if isinstance(raw, dict):
                return {self._clean_var_name(str(k)): str(v or "") for k, v in raw.items()}
        except Exception:
            pass
        return None

    def _safe_get_cloud(self, name: str, transport: str = "external") -> str:
        clean = self._clean_var_name(name)
        if transport == "direct":
            with self._direct_lock:
                return self._direct_vars.get(clean, "")
        if self.cloud is None:
            return ""
        try:
            val = self.cloud.get_var(clean)
            if val is not None and str(val) != "":
                return str(val)
        except Exception:
            pass
        all_vars = self._read_external_all_vars()
        if all_vars is not None:
            return all_vars.get(clean, "")
        return ""

    def _read_external_reqs(self) -> tuple[str, str]:
        """Read REQ_0 and REQ_1 preferring get_all_vars() (matches /health cloud_vars_seen)."""
        all_vars = self._read_external_all_vars()
        if all_vars is not None:
            req0 = all_vars.get("REQ_0", "")
            req1 = all_vars.get("REQ_1", "")
            if req0 or req1:
                return req0, req1
        return (
            self._safe_get_cloud("REQ_0", transport="external"),
            self._safe_get_cloud("REQ_1", transport="external"),
        )

    def _snapshot_external_vars(self) -> dict[str, str]:
        all_vars = self._read_external_all_vars()
        if all_vars is None:
            return {}
        return {k: v[:36] for k, v in all_vars.items()}

    def _build_telemetry_packet(self) -> str:
        with self._hb_lock:
            self._heartbeat_tick = (self._heartbeat_tick + 1) % 9999
            if self._heartbeat_tick == 0:
                self._heartbeat_tick = 1
            tick = self._heartbeat_tick
        g31_left = max(0, MODELS["gemma_31b"].rpd - self.orch.quota.daily_count("gemma_31b"))
        d2_left = max(0, MODELS["decision_2"].rpd - self.orch.quota.daily_count("decision_2"))
        lat = min(9999, max(0, self._last_latency_ms))
        return f"{tick:04d}{g31_left:05d}{d2_left:05d}{lat:04d}"

    def _publish_telemetry(self, broadcast_external: bool = True) -> None:
        pkt = self._build_telemetry_packet()
        self._last_telemetry_sent = pkt
        transport = "both" if broadcast_external else "direct"
        self._safe_set_cloud("TELEMETRY", pkt, transport=transport)

    def _direct_heartbeat_loop(self) -> None:
        """Independent 3.5-second heartbeat for Direct /cloud WS clients (never blocked by external cloud)."""
        while self._running:
            time.sleep(self.DIRECT_HEARTBEAT_INTERVAL_S)
            with self._direct_lock:
                has_clients = bool(self._direct_clients)
            if has_clients:
                try:
                    self._publish_telemetry(broadcast_external=False)
                except Exception:
                    pass

    def _register_turn(self, transport: str, session_id: int, client_id: Optional[int] = None) -> tuple[int, int]:
        with self._turn_lock:
            skey = (transport, session_id)
            sgen = self._session_turn_gen.get(skey, 0) + 1
            self._session_turn_gen[skey] = sgen
            cgen = 0
            if client_id is not None:
                cgen = self._client_turn_gen.get(client_id, 0) + 1
                self._client_turn_gen[client_id] = cgen
            return sgen, cgen

    def _is_turn_stale(
        self,
        transport: str,
        session_id: int,
        sess_gen: int,
        client_id: Optional[int] = None,
        cli_gen: int = 0,
    ) -> bool:
        with self._turn_lock:
            if sess_gen and self._session_turn_gen.get((transport, session_id), 0) != sess_gen:
                return True
            if client_id is not None and cli_gen and self._client_turn_gen.get(client_id, 0) != cli_gen:
                return True
            return False

    def _stream_packets_with_ack(
        self,
        session_id: int,
        packets: list[str],
        transport: str,
        sess_gen: int = 0,
        client_id: Optional[int] = None,
        cli_gen: int = 0,
    ) -> None:
        """
        Streams encoded packets over RES_0 and RES_1 alternating for throughput,
        listening to Scratch's ACK variable for Mod-97 confirmation or resend.
        Immediately aborts if superseded by a newer prompt (zero stale replies!).
        """
        total = len(packets)
        idx = 1
        retries = 0
        while idx <= total:
            if self._is_turn_stale(transport, session_id, sess_gen, client_id, cli_gen):
                log.info("[SID %04d|%s] Aborted stale stream at chunk %d/%d (newer prompt active).", session_id, transport, idx, total)
                return
            pipe = "RES_0" if (idx % 2 == 1) else "RES_1"
            self._safe_set_cloud(pipe, packets[idx - 1], transport=transport)
            log.info(
                "[SID %04d|%s] Sent chunk %d/%d on %s (%d digits)",
                session_id,
                transport,
                idx,
                total,
                pipe,
                len(packets[idx - 1]),
            )

            if idx == total:
                break

            acked = False
            retry_requested = False
            deadline = time.time() + 4.5
            while time.time() < deadline:
                if self._is_turn_stale(transport, session_id, sess_gen, client_id, cli_gen):
                    log.info("[SID %04d|%s] Aborted stale ACK wait at chunk %d/%d.", session_id, transport, idx, total)
                    return
                ack_raw = re.sub(r"\D", "", self._safe_get_cloud("ACK", transport=transport))
                if len(ack_raw) >= 8 and int(ack_raw[0:4]) == session_id:
                    ack_idx = int(ack_raw[4:6])
                    retry_flag = int(ack_raw[6:8])
                    if ack_idx == idx:
                        if retry_flag == 1 and retries < 2:
                            log.warning("[SID %04d|%s] Mod-97 retry requested for chunk %d", session_id, transport, idx)
                            retries += 1
                            retry_requested = True
                            break
                        acked = True
                        break
                time.sleep(0.08 if transport == "direct" else 0.18)

            if retry_requested:
                continue
            if acked or time.time() >= deadline:
                idx += 1
                retries = 0

    def handle_decoded_prompt(
        self,
        session_id: int,
        mode: str,
        prompt_text: str,
        transport: str = "external",
        sess_gen: int = 0,
        client_id: Optional[int] = None,
        cli_gen: int = 0,
    ) -> None:
        t_start = time.time()
        log.info("[SID %04d|%s] Prompt (%s, gen=%d): %s", session_id, transport, mode, sess_gen, prompt_text[:100])
        self.total_prompts_handled += 1
        self.last_prompt_seen = prompt_text[:120]
        self.last_req_ts = t_start

        if self._is_turn_stale(transport, session_id, sess_gen, client_id, cli_gen):
            return

        # Immediate routing pulse + fresh telemetry tick on Scratch HUD
        try:
            self._safe_set_cloud(
                "RES_0",
                ScratchCipherCodec.build_response_packets(
                    session_id, "Routing request...", model_badge="01", status_code=ScratchCipherCodec.STATUS_ROUTING
                )[0],
                transport=transport,
            )
        except Exception:
            pass

        def on_status(msg: str) -> None:
            if self._is_turn_stale(transport, session_id, sess_gen, client_id, cli_gen):
                return
            st = ScratchCipherCodec.STATUS_SEARCHING
            if "antigravity" in msg.lower():
                st = ScratchCipherCodec.STATUS_ANTIGRAVITY
            pkt = ScratchCipherCodec.build_response_packets(
                session_id, msg[:80], model_badge="05" if st == "03" else "01", status_code=st
            )[0]
            try:
                self._safe_set_cloud("RES_0", pkt, transport=transport)
            except Exception:
                pass

        try:
            # Stay safely under ScratchLLM.sb3's 38-50s timeout unless Antigravity long_horizon (180s)
            latency_cap = None if mode == "long_horizon" else 22.0
            res = self.orch.handle(
                prompt_text,
                user_id=f"scratch_{session_id}",
                on_status=on_status,
                forced_mode=None if mode == "auto" else mode,
                max_latency_s=latency_cap,
            )
            if self._is_turn_stale(transport, session_id, sess_gen, client_id, cli_gen):
                log.info("[SID %04d|%s] Dropping completed stale reply (newer prompt superseded gen=%d).", session_id, transport, sess_gen)
                return
            self._last_latency_ms = res.latency_ms
            self.last_prompt_error = ""
            self.last_reply_preview = res.scratch_reply[:140]
            badge = ScratchCipherCodec.model_to_badge(res.final_model)
            packets = ScratchCipherCodec.build_response_packets(
                session_id=session_id,
                text=res.scratch_reply,
                model_badge=badge,
                status_code=ScratchCipherCodec.STATUS_DATA,
            )
            # Ensure Scratch observes the routing->data transition even for instant replies
            min_gap = 0.25 if transport == "direct" else 0.55
            if time.time() - t_start < min_gap:
                time.sleep(min_gap - (time.time() - t_start))
            if self._is_turn_stale(transport, session_id, sess_gen, client_id, cli_gen):
                return
            self._stream_packets_with_ack(
                session_id,
                packets,
                transport=transport,
                sess_gen=sess_gen,
                client_id=client_id,
                cli_gen=cli_gen,
            )
            log.info(
                "[SID %04d|%s] Completed via %s (%dms, %d packets, tool=%s)",
                session_id,
                transport,
                res.final_model,
                res.latency_ms,
                len(packets),
                f"{res.specialist_used or 'none'} helpers={','.join(getattr(res, 'helpers_used', []) or ['none'])}",
            )
        except Exception as exc:
            err_str = str(exc).replace("\n", " ").strip()
            self.last_prompt_error = err_str[:180]
            self.last_reply_preview = f"Bridge error: {err_str[:100]}"
            log.exception("[SID %04d|%s] Processing error: %s", session_id, transport, exc)
            # IMPORTANT: ScratchLLM.sb3 only displays packets with STATUS_DATA ("10") and ignores "99" until 28s timeout!
            err_pkt = ScratchCipherCodec.build_response_packets(
                session_id,
                f"Bridge error: {err_str[:100]}",
                model_badge="12",
                status_code=ScratchCipherCodec.STATUS_DATA,
            )[0]
            if self._is_turn_stale(transport, session_id, sess_gen, client_id, cli_gen):
                return
            if time.time() - t_start < 0.25:
                time.sleep(0.25 - (time.time() - t_start))
            try:
                self._safe_set_cloud("RES_0", err_pkt, transport=transport)
            except Exception:
                pass

    def _ingest_request_packet(
        self,
        tag: str,
        raw: str,
        transport: str,
        from_event: bool = False,
        client_id: Optional[int] = None,
    ) -> None:
        raw_clean = re.sub(r"\D", "", str(raw or ""))
        if not raw_clean or raw_clean == "0":
            return
        now = time.time()
        with self._parts_lock:
            if transport == "external" and not from_event:
                prev = self._last_req0 if tag == "REQ_0" else self._last_req1
                if raw_clean == prev:
                    return
                if tag == "REQ_0":
                    self._last_req0 = raw_clean
                else:
                    self._last_req1 = raw_clean
            else:
                # Event-driven or direct WS: sync polling cursor and suppress duplicate poll/event double-fire within 1.5s
                if transport == "external":
                    if tag == "REQ_0":
                        self._last_req0 = raw_clean
                    else:
                        self._last_req1 = raw_clean
                rkey = (tag, raw_clean)
                prev_ts = self._recent_packets.get(rkey, 0.0)
                if now - prev_ts < 1.5:
                    return
                self._recent_packets[rkey] = now
                if len(self._recent_packets) > 64:
                    cutoff = now - 10.0
                    self._recent_packets = {k: ts for k, ts in self._recent_packets.items() if ts >= cutoff}

        parsed = ScratchCipherCodec.parse_request_packet(raw_clean)
        if not parsed:
            return
        if not parsed["checksum_ok"]:
            log.warning("Dropped corrupted %s packet on %s (Mod-97 checksum mismatch).", tag, transport)
            return

        sid = parsed["session_id"]
        full_prompt: Optional[str] = None
        mode = parsed["mode"]
        with self._parts_lock:
            key = (transport, sid)
            tot = max(1, int(parsed["total_chunks"]))
            if tot == 1:
                self._pending_parts.pop(key, None)
                full_prompt = parsed["text"]
            else:
                bucket = self._pending_parts.get(key)
                if not bucket or bucket.get(-1) != tot or (now - float(bucket.get(-2, 0.0))) > 20.0:
                    bucket = {-1: tot, -2: now}
                    self._pending_parts[key] = bucket
                bucket[-2] = now
                bucket[parsed["chunk_idx"]] = parsed["text"]
                chunk_keys = [k for k in bucket if k > 0]
                if len(chunk_keys) >= tot:
                    full_prompt = "".join(str(bucket[i]) for i in sorted(chunk_keys))
                    del self._pending_parts[key]

        if full_prompt is not None:
            # Bump turn generation immediately so any older in-flight prompt aborts & NEVER sends stale packets!
            sess_gen, cli_gen = self._register_turn(transport, sid, client_id)
            threading.Thread(
                target=self.handle_decoded_prompt,
                args=(sid, mode, full_prompt, transport, sess_gen, client_id, cli_gen),
                name=f"prompt-{transport}-{sid}-g{sess_gen}",
                daemon=True,
            ).start()

    def _stop_external_events(self) -> None:
        if self._events_handler is not None:
            try:
                self._events_handler.stop()
            except Exception:
                pass
            self._events_handler = None
        self._events_active = False

    def _start_external_events(self) -> None:
        """Attach real-time scratchattach WebSocket cloud listener alongside polling."""
        self._stop_external_events()
        self._events_error = ""
        if self.cloud is None:
            return
        if not hasattr(self.cloud, "events"):
            self._events_error = f"{type(self.cloud).__name__} has no .events() method (using polling)"
            return
        try:
            events = self.cloud.events()

            @events.event
            def on_set(activity: Any) -> None:
                vname = self._clean_var_name(str(getattr(activity, "var", None) or getattr(activity, "name", "")))
                vval = str(getattr(activity, "value", "") or "")
                if vname in ("REQ_0", "REQ_1"):
                    self._ingest_request_packet(vname, vval, transport="external", from_event=True)

            start_params = _callable_params(getattr(events, "start", None))
            start_kwargs: dict[str, Any] = {}
            if "thread" in start_params:
                start_kwargs["thread"] = True
            if "ignore_exceptions" in start_params:
                start_kwargs["ignore_exceptions"] = True

            if start_kwargs:
                events.start(**start_kwargs)
            else:
                # If start() is blocking without a thread kwarg, run it in a daemon thread
                threading.Thread(target=events.start, name="scratchattach-events", daemon=True).start()

            self._events_handler = events
            self._events_active = True
            log.info("Attached live %s cloud events listener for REQ_0/REQ_1.", self.cloud_backend)
        except Exception as exc:
            self._events_active = False
            self._events_error = f"{type(exc).__name__}: {exc}"[:160]
            log.warning("Could not start cloud events listener (falling back to polling): %s", exc)

    def _poll_once(self) -> None:
        req0, req1 = self._read_external_reqs()
        if req0:
            self._ingest_request_packet("REQ_0", req0, transport="external", from_event=False)
        if req1:
            self._ingest_request_packet("REQ_1", req1, transport="external", from_event=False)

    def run_forever(self) -> None:
        self._running = True
        # Start independent 3.5s heartbeat thread for Direct /cloud WS clients
        threading.Thread(target=self._direct_heartbeat_loop, name="direct-ws-hb", daemon=True).start()
        last_hb = 0.0
        while self._running:
            try:
                if self.cloud_backend == "direct":
                    if not self.connected:
                        self.connected = True
                        self.connect_stage = "online_direct_ws"
                        self.last_error = ""
                        log.info("ScratchLLM Direct /cloud WebSocket Bridge ONLINE for project %s!", self.project_id)
                    if time.time() - last_hb >= self.HEARTBEAT_INTERVAL_S:
                        self._publish_telemetry(broadcast_external=False)
                        last_hb = time.time()
                    time.sleep(0.5)
                    continue

                if self.cloud is None:
                    self.cloud = self._connect_cloud()
                    self.connect_stage = "syncing_vars"
                    init_req0, init_req1 = self._read_external_reqs()
                    self._last_req0 = re.sub(r"\D", "", init_req0)
                    self._last_req1 = re.sub(r"\D", "", init_req1)
                    self._start_external_events()
                    self.connected = True
                    self.connect_stage = "online"
                    self.last_error = ""
                    log.info(
                        "ScratchLLM 24/7 Cloud Bridge ONLINE (%s) for project %s!",
                        self.cloud_backend,
                        self.project_id,
                    )
                    self._publish_telemetry(broadcast_external=True)
                    last_hb = time.time()

                self._poll_once()
                if time.time() - last_hb >= self.HEARTBEAT_INTERVAL_S:
                    self._publish_telemetry(broadcast_external=True)
                    last_hb = time.time()
                time.sleep(0.35)
            except KeyboardInterrupt:
                log.info("Shutting down cleanly.")
                self._stop_external_events()
                self._running = False
            except Exception as exc:
                self._stop_external_events()
                self.connected = False
                self.connect_stage = "retrying"
                self.cloud = None
                self.last_error = str(exc)[:140]
                log.warning("Cloud loop error (%s); retrying in 3s...", exc)
                if time.time() - last_hb >= self.HEARTBEAT_INTERVAL_S:
                    self._publish_telemetry(broadcast_external=False)
                    last_hb = time.time()
                time.sleep(3.0)

    def health_summary(self, host: str = "") -> dict[str, Any]:
        with self._direct_lock:
            ws_clients = len(self._direct_clients)
            ws_total = self._direct_total_conns
            ws_last_hs = self._direct_last_handshake
            direct_tele = self._direct_vars.get("TELEMETRY", "0")
        ws_url = f"wss://{host}/cloud" if host else ""
        tw_direct_url = (
            f"https://turbowarp.org/{self.project_id}?cloud_host={ws_url}&hqpen" if ws_url else ""
        )
        return {
            "ok": True,
            "service": "ScratchLLM Free 24/7 Cloud Bridge",
            "project_id": self.project_id,
            "project_url": f"https://scratch.mit.edu/projects/{self.project_id}/",
            "cloud_backend": self.cloud_backend,
            "bridge_connected": self.connected or self.direct_ws_enabled,
            "external_cloud_connected": self.connected,
            "connect_stage": self.connect_stage,
            "direct_ws_enabled": self.direct_ws_enabled,
            "direct_ws_clients": ws_clients,
            "direct_ws_total_conns": ws_total,
            "direct_ws_last_handshake": ws_last_hs,
            "direct_ws_options": self.direct_ws_options,
            "direct_ws_url": ws_url,
            "turbowarp_direct_url": tw_direct_url,
            "flask_sock_version": _pkg_version("flask-sock"),
            "simple_websocket_version": _pkg_version("simple-websocket"),
            "thread_alive": bool(_THREAD is not None and _THREAD.is_alive()),
            "worker_pid": os.getpid(),
            "heartbeat_tick": self._heartbeat_tick,
            "last_telemetry_sent": self._last_telemetry_sent or direct_tele,
            "cloud_vars_seen": self._snapshot_external_vars(),
            "scratch_new_scratcher": self.scratch_new_scratcher,
            "events_listener_active": self._events_active,
            "events_listener_error": self._events_error,
            "prompts_handled": self.total_prompts_handled,
            "last_prompt_seen": self.last_prompt_seen,
            "last_reply_preview": self.last_reply_preview,
            "last_prompt_error": self.last_prompt_error,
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
    from flask import Flask, Response, jsonify, request  # type: ignore

    app = Flask(__name__)
    ws_server_options = _build_ws_server_options()
    app.config["SOCK_SERVER_OPTIONS"] = ws_server_options

    _, init_bridge = ensure_bridge_started(start_thread=False)

    # Native Direct Cloud WebSocket host (`/cloud`) via flask-sock
    ws_enabled = False
    try:
        from flask_sock import Sock  # type: ignore

        sock_init_params = _callable_params(Sock.__init__)
        sock_kwargs: dict[str, Any] = {}
        if "cors_allowed_origins" in sock_init_params and "cors_allowed_origins" in ws_server_options:
            sock_kwargs["cors_allowed_origins"] = ws_server_options["cors_allowed_origins"]
        if "cors_trust_forwarded_headers" in sock_init_params and "cors_trust_forwarded_headers" in ws_server_options:
            sock_kwargs["cors_trust_forwarded_headers"] = ws_server_options["cors_trust_forwarded_headers"]

        sock = Sock(app, **sock_kwargs)
        route_params = _callable_params(sock.route)
        route_kwargs: dict[str, Any] = {}
        if "cors_allowed_origins" in route_params and "cors_allowed_origins" in ws_server_options:
            route_kwargs["cors_allowed_origins"] = ws_server_options["cors_allowed_origins"]

        @sock.route("/cloud", **route_kwargs)
        def direct_cloud_ws(ws: Any) -> None:
            _, bridge = ensure_bridge_started(start_thread=True)
            bridge.direct_ws_enabled = True
            bridge.direct_ws_options = ws_server_options
            bridge.handle_direct_ws(ws)

        @sock.route("/cloud/", **route_kwargs)
        def direct_cloud_ws_slash(ws: Any) -> None:
            _, bridge = ensure_bridge_started(start_thread=True)
            bridge.direct_ws_enabled = True
            bridge.direct_ws_options = ws_server_options
            bridge.handle_direct_ws(ws)

        ws_enabled = True
        log.info("Direct /cloud WS enabled with options=%s", ws_server_options)
    except ImportError:
        log.warning("flask-sock not installed; add `flask-sock>=1.0.0` to requirements.txt to enable Direct /cloud WS.")

    init_bridge.direct_ws_enabled = ws_enabled
    init_bridge.direct_ws_options = ws_server_options

    @app.before_request
    def _ensure_worker_bridge() -> None:
        _, bridge = ensure_bridge_started(start_thread=True)
        bridge.direct_ws_enabled = ws_enabled
        bridge.direct_ws_options = ws_server_options

    @app.get("/")
    def index() -> Any:
        _, bridge = ensure_bridge_started(start_thread=True)
        bridge.direct_ws_enabled = ws_enabled
        bridge.direct_ws_options = ws_server_options
        h = bridge.health_summary(host=request.host)
        dot = "#22C55E" if h["bridge_connected"] else "#F59E0B"
        state = "ONLINE" if h["bridge_connected"] else "CONNECTING"
        tw_btn = ""
        if h["direct_ws_enabled"] and h["turbowarp_direct_url"]:
            tw_btn = (
                f'<p style="margin-top:14px">'
                f'<a href="{h["turbowarp_direct_url"]}" target="_blank" '
                f'style="display:inline-block;padding:10px 14px;border-radius:10px;background:#2563EB;color:#fff;font-weight:700">'
                f'Launch ScratchLLM on TurboWarp (Direct Cloud)</a></p>'
            )
        html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>ScratchLLM Cloud Bridge</title>
<style>
body{{margin:0;font-family:system-ui,-apple-system,sans-serif;background:#070B16;color:#F8FAFC;display:flex;align-items:center;justify-content:center;min-height:100vh}}
.card{{background:#0F172A;border:1px solid #1E293B;border-radius:16px;padding:28px 32px;max-width:540px;width:92%;box-shadow:0 20px 50px rgba(0,0,0,.45)}}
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
  <div class="kv"><div class="k">Direct WS Clients</div><div class="v">{h['direct_ws_clients']}</div></div>
  <div class="kv"><div class="k">Prompts Served</div><div class="v">{h['prompts_handled']}</div></div>
  <div class="kv"><div class="k">Last Latency</div><div class="v">{h['last_latency_ms']} ms</div></div>
</div>
{tw_btn}
<p style="margin-top:16px;font-size:12px">Endpoints: <a href="/health">/health</a> · <a href="/status">/status</a></p>
</div></body></html>"""
        return Response(html, mimetype="text/html")

    @app.get("/health")
    def health() -> Any:
        _, bridge = ensure_bridge_started(start_thread=True)
        bridge.direct_ws_enabled = ws_enabled
        bridge.direct_ws_options = ws_server_options
        return jsonify(bridge.health_summary(host=request.host))

    @app.get("/status")
    def status() -> Any:
        orch, bridge = ensure_bridge_started(start_thread=True)
        bridge.direct_ws_enabled = ws_enabled
        bridge.direct_ws_options = ws_server_options
        return jsonify({
            "bridge": bridge.health_summary(host=request.host),
            "orchestrator": orch.full_status(),
        })

    return app


# Export WSGI `app` directly for Gunicorn (`gunicorn --workers 1 --threads 16 --timeout 120 --bind 0.0.0.0:$PORT render_scratch_server:app`)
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
