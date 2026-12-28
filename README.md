# ScratchLLM v5 — Native Scratch 3.0 AI Powered by Gemma 4 31B & a Multi-AI Swarm

[![Scratch Project](https://img.shields.io/badge/Scratch-Project%20%231454556046-4D97FF?logo=scratch&logoColor=white)](https://scratch.mit.edu/projects/1454556046/)
[![Launch on TurboWarp HD](https://img.shields.io/badge/TurboWarp-Play%20in%20HD-FF4C4C)](https://turbowarp.org/1454556046?cloud_host=wss://scratchllm-bridge.onrender.com/cloud&hqpen)
[![100% Native Scratch 3.0](https://img.shields.io/badge/Frontend-100%25%20Native%20Scratch%203.0-10B981)](#how-it-works)
[![Backend](https://img.shields.io/badge/Backend-Gemma%204%2031B%20%2B%20Multi--AI%20Mesh-6366F1)](#how-smart-is-the-ai)

**ScratchLLM** is a full AI assistant running inside **100% native Scratch 3.0** (pure Scratch blocks + the built-in Pen extension—no modded runtimes or external extensions required). It features a zero-blur vector clone interface, an encrypted dual-pipe cloud variable bridge, and a Python multi-API orchestrator led by **Gemma 4 31B** with automatic failover across **Groq, xAI Grok, Cerebras, Gemini Flash Lite, OpenRouter, Cloudflare Workers AI**, and more.

## Quick Start (Just Want to Try It?)

1. Open the live HD TurboWarp link below:
   **https://turbowarp.org/1454556046?cloud_host=wss://scratchllm-bridge.onrender.com/cloud&hqpen**
2. **Stay on the Project Page** (do **not** click *See inside*—TurboWarp automatically disables cloud variables whenever the editor is open).
3. Click the **Green Flag** and wait ~2–5 seconds for the top-right pill to turn green (**ONLINE**). *(If the free Render bridge was asleep, the first wake-up takes ~15–30 seconds—you can still ask a question right away and ScratchLLM will hold a 36-second wake window and auto-retry once.)*
4. Click **ASK AI** (or press **Space**) to send a message, or click the **ModeDeck** card on the left to toggle between **AUTO** and **CHAT**.

## How Smart Is the AI?

ScratchLLM is not a single-prompt wrapper—it uses a multi-stage orchestration pipeline designed to make **Gemma 4 31B** dramatically more accurate, up-to-date, and reliable inside Scratch's 256-digit cloud limits.

### Two Focused Modes

| Mode | Wire Lane | What It Does | Best For |
| :--- | :--- | :--- | :--- |
| **AUTO** (`Gemma 4 + APIs`) | Smart Swarm | Keeps **Gemma 4 31B** as the default synthesizer while summoning parallel helper APIs, live web search, exact math, vector memory, and coding/reasoning co-pilot models whenever a question needs them. | Coding, math, live facts, weather/crypto/movies/anime, multi-step reasoning, everyday questions |
| **CHAT** (`Gemma 4 31B`) | Direct Chat | Routes straight to **Gemma 4 31B** with lightweight session vector memory and zero helper overhead. | Fast back-and-forth conversation, brainstorming, writing |

### What Happens Behind the Scenes in `AUTO` Mode

1. **Smart Front Router & Safety Gate (`gemini-decision-2`)**: Scores intent, complexity, safety, web-freshness, math/code needs, and specialist API triggers at zero output-token cost (with an instant heuristic backup if offline).
2. **Parallel Helper Fan-Out** *(all run concurrently in a single window to assist Gemma 4 31B)*:
   - **Exact Deterministic Math (`SafeMathEngine`)**: AST-whitelisted `<1ms` evaluator solves arithmetic, percentages (`15% of 240`), powers, factorials, trig, and logs deterministically so the AI never makes mental-math mistakes.
   - **Specialist Coding & Reasoning Co-Pilots**: Complex coding prompts pull a concise technical brief and edge-case check from coding co-pilots (`groq_qwen`, `zai_glm`, `xai_grok`, `kilo`, `opencode`, `flash_35`), while logic/proof prompts pull a verification brief from reasoning co-pilots (`flash_35`, `groq_120b`, `xai_grok`, `cerebras_ai`).
   - **Live Web Search (`MultiSearchEngine`)**: Searches across Tavily, You.com, Google Custom Search, and DuckDuckGo (`ddgs`) for current 2026 events and facts.
   - **Live Specialist APIs (`SpecialistToolkit`)**: Pulls structured real-time data for weather (Open-Meteo / OpenWeather), crypto prices (CoinGecko), currency exchange rates (Frankfurter), country facts (REST Countries), public holidays (Nager.Date), movies/TV (TMDB), anime/manga (AniList GraphQL), recipes (Spoonacular), GitHub repos, URL extraction/summarization (TinyFish / ApyHub), and media/GIFs (Unsplash / GIPHY).
   - **Long-Term Session Vector Memory**: Uses `gemini-embedding-2` / `gemini-embedding-001` stored in SQLite to recall relevant past Q&As for your session.
   - **Long-Horizon Agent (`Antigravity`)**: Explicit `"deep research"` / `"long horizon"` / `"full report"` prompts trigger an extended 180-second background research lane synthesized by Gemma 4 31B.
3. **Flagship Synthesis & Self-Audit (`gemini-decision-1`)**: Gemma 4 31B combines all verified evidence into one clean answer. For non-trivial replies, a back-end auditor checks accuracy and Scratch formatting—triggering a targeted revision or peer-critic fix if a draft misses the mark.
4. **Universal Automatic Fallback Mesh (30 Endpoints)**: If Gemma 4 31B hits a rate limit, timeout (`14s` cap per external call), or outage, ScratchLLM automatically fails over with per-provider SQLite RPM/TPM/RPD tracking and cooldowns:
   `Gemma 4 31B` → `Gemma 4 26B` → `Groq (gpt-oss-120b / qwen3.8-27b / gpt-oss-20b)` → `xAI Grok (grok-3-mini)` → `Cerebras (llama-3.3-70b)` → `Gemini 3.5 / 3.1 Flash Lite` → `OpenRouter` → `Cloudflare Workers AI` → `Z.AI` → `Kilo` → `OpenCode` → `OpenAI` → `Vercel AI` → `Requesty / APInex / Arena / FreeAI` → emergency sweep across any remaining configured keys.
5. **On-Device Scratch Orchestrator**: Even before packets leave Scratch, the native `Orchestrator` sprite handles instant `0ms` slash commands, clamps prompts safely to 240 characters, scores intent locally for adaptive timeouts, and provides built-in offline answers if the bridge is unreachable.

## How It Works

```mermaid
flowchart LR
    A["Scratch 3.0 Frontend (14 Sprites, Vector Clones)"] -->|"Encrypted REQ_0 / REQ_1 (Rolling Cipher + Mod-97)"| B["Render Cloud Bridge (Direct /cloud WS or TurboWarp/Scratch Cloud)"]
    B -->|"Decoded Prompt + Turn Gen ID"| C["FlagshipOrchestrator (Decision 2 + Parallel API Swarm + Gemma 4 31B)"]
    C -->|"Universal Fallback Mesh (Groq, xAI Grok, Cerebras, OpenRouter, etc.)"| C
    C -->|"Chunked RES_0 / RES_1 + Model Badge (01..19)"| B
    B -->|"Dual-Pipe Stream + 3.5s/5.5s TELEMETRY Heartbeat"| A
    A -->|"Mod-97 Verified ACK"| B
```

### Key Engineering Highlights

- **Zero-Blur Vector Clone UI**: Every HUD readout, telemetry line, flat-edge chat bubble, scrollbar thumb, and chat character is rendered as a full-resolution SVG vector clone (staying strictly below Scratch's 300-clone limit with an automatic synchronized Pen-layer fallback past 252 clones so zero characters are ever hidden or dropped).
- **Encrypted Dual-Pipe Cloud Protocol**: Uses 6 cloud variables (`☁ REQ_0`, `☁ REQ_1`, `☁ RES_0`, `☁ RES_1`, `☁ ACK`, `☁ TELEMETRY`), a 95-character case-sensitive codec (`01..95`), a session-seeded rolling cipher (`KEY = (SESSION_ID mod 89) + 7`), and a weighted **Mod-97 checksum** verified on both Scratch and Python.
- **Anti-Stale-Reply Protection (Double Layer)**:
  - **Server-side turn cancellation**: Each incoming prompt bumps a per-session and per-WebSocket-client generation ID so older in-flight workers abort immediately (even mid-stream or mid-ACK) and never transmit stale replies.
  - **Client-side `SESSION_ID` rotation & Cancel-and-Ask**: Clicking **ASK AI** or **CLEAR CHAT** while a turn is busy cleanly cancels the old turn, rotates to a guaranteed-different `SESSION_ID` and cipher key (blocking any late packet via `SID_MATCH`), and immediately accepts your new question. Timeouts and errors rotate `SESSION_ID` automatically as well.
- **Rock-Solid Heartbeat & Live Telemetry**: The server streams an 18-digit `☁ TELEMETRY` packet (`[TICK:4][GEMMA_RPD:5][D2_RPD:5][LATENCY_MS:4]`) every **3.5s** on Direct WS (**5.5s** on external cloud) plus instantly on connect/handshake. Scratch never counts heartbeat misses while waiting for a reply and tolerates 6 idle misses (24s+) before switching to offline status.

## Built-In Slash Commands (Instant, 0 API Calls)

Type any of these directly into the Scratch prompt box:

| Command | Action |
| :--- | :--- |
| `/help` | List modes and all valid commands |
| `/mode` | Toggle between **AUTO** and **CHAT** |
| `/auto` | Switch to **AUTO** (`Gemma 4 + APIs`) |
| `/chat` or `/gemma` | Switch to **CHAT** (`Gemma 4 31B` direct) |
| `/status` | Show bridge state, active route, `SESSION_ID`, cipher key, heartbeat tick, remaining RPD, and latency |
| `/ping` | Quick live bridge latency and heartbeat check |
| `/new` | Rotate to a fresh `SESSION_ID` and cipher key (starts a clean memory session) |
| `/trace` | Toggle the on-screen `DEBUG_TRACE` live orchestrator log |
| `/clear` | Clear chat history (also cleanly cancels any in-flight request) |

## Self-Hosting Your Own Free 24/7 Bridge (Render)

### Repository Files

| File | Purpose |
| :--- | :--- |
| `flagship_scratch_llm.py` | Multi-API orchestrator (`Gemma 4 31B` + parallel helpers + 30-endpoint fallback mesh + SQLite quota & vector memory) |
| `render_scratch_server.py` | Flask HTTP dashboard (`/`, `/health`, `/status`), built-in TurboWarp-compatible Direct WebSocket host (`/cloud`), and optional external cloud bridge |
| `requirements.txt` | Python dependencies (`google-genai`, `scratchattach`, `ddgs`, `flask`, `flask-sock`, `simple-websocket`, `gunicorn`) |
| `ScratchLLM.sb3` | Native Scratch 3.0 project file (upload to Scratch or load directly in TurboWarp) |

### Step 1: Deploy the Backend on Render (Free Tier)

1. Fork or push `flagship_scratch_llm.py`, `render_scratch_server.py`, and `requirements.txt` to a GitHub repository.
2. In [Render](https://render.com/), create a new **Web Service** connected to your repo.
3. Set the build and start commands:
   - **Build Command:**
     ```bash
     pip install -r requirements.txt
     ```
   - **Start Command** *(must use `--workers 1 --threads 16` so `/health`, `/cloud` WebSockets, and the bridge share one live state)*:
     ```bash
     gunicorn --workers 1 --threads 16 --timeout 120 --bind 0.0.0.0:$PORT render_scratch_server:app
     ```
4. Add your **Environment Variables** in Render's **Environment** tab:

   **Required (at least one AI key—`GEMINI_API_KEY` recommended for Gemma 4 31B #1):**
   ```env
   GEMINI_API_KEY=your_google_ai_studio_key
   SCRATCH_PROJECT_ID=1454556046
   CLOUD_BACKEND=direct
   ```
   *(Set `CLOUD_BACKEND=turbowarp` if you also want to bridge TurboWarp's public cloud alongside Direct `/cloud` WS, or `CLOUD_BACKEND=scratch` with `SCRATCH_USERNAME` and `SCRATCH_SESSION_ID` for official Scratch cloud.)*

   **Recommended Fallback AI Keys (all optional—add whichever you have):**
   ```env
   GROQ_API_KEY=...
   XAI_API_KEY=...          # GROK_API_KEY is also accepted automatically
   CEREBRAS_API_KEY=...
   OPENROUTER_API_KEY=...
   CLOUDFLARE_API_TOKEN=...
   CLOUDFLARE_ACCOUNT_ID=...
   ZAI_API_KEY=...
   KILO_API_KEY=...
   OPENCODE_API_KEY=...
   OPENAI_API_KEY=...
   VERCEL_API_KEY=...
   ```

   **Optional Search & Specialist Data Keys** *(Open-Meteo, DuckDuckGo `ddgs`, REST Countries, Frankfurter FX, Nager.Date, AniList, and DiceBear already work with zero keys)*:
   ```env
   TAVILY_API_KEY=...
   YOU_API_KEY=...
   COINGECKO_API_KEY=...
   TMDB_API_KEY=...
   SPOONACULAR_API_KEY=...
   OPENWEATHER_API_KEY=...
   GITHUB_TOKEN=...
   GIPHY_API_KEY=...
   ```

5. Once deployed, open `https://<your-render-app>.onrender.com/health` and confirm `"ok": true` and `"direct_ws_enabled": true`.

### Step 2: Load `ScratchLLM.sb3` and Connect

1. Upload `ScratchLLM.sb3` to your own Scratch project (or open it in TurboWarp) and note your Scratch project ID.
2. Launch via TurboWarp with your Render app's `/cloud` WebSocket endpoint and high-quality pen enabled:
   ```text
   https://turbowarp.org/<YOUR_PROJECT_ID>?cloud_host=wss://<your-render-app>.onrender.com/cloud&hqpen
   ```
3. Stay on the **Project Page**, press the **Green Flag**, and start chatting!

### Running Locally (Optional)

```bash
pip install -r requirements.txt
cp flagship_env_template.txt .env   # Add your API keys to .env (never commit .env!)
python render_scratch_server.py
```

The local bridge serves the dashboard at `http://localhost:10000`, health diagnostics at `/health`, and the Direct WebSocket cloud host at `ws://localhost:10000/cloud`.

## Troubleshooting

- **Stays on `SYNCING` or `LOCAL` in TurboWarp**: Make sure you are on the **Project Page** (not *See inside*), your URL includes `?cloud_host=wss://<your-render-app>.onrender.com/cloud&hqpen`, and your Render service is awake by opening `/health` in a tab.
- **First reply takes ~20 seconds**: Render's Free tier spins down after ~15 minutes of inactivity. Wait for the first wake-up—subsequent replies run in a few seconds, or use a free HTTP ping service on `/health` every 10–14 minutes to keep it warm.
- **Want to verify which AI answered?** Look at the live model pill in the top header bar (e.g., `Gemma 4 31B`, `Gemma4+Swarm`, `Gemma4 + Code`, `Groq Fallback`, `xAI Grok`, `Cerebras AI`, `OpenRouter`, `Cloudflare AI`) or type `/trace` to inspect the live routing log.

## Credits

Created by **Kenny050405** — built for 100% native Scratch 3.0 & TurboWarp.
