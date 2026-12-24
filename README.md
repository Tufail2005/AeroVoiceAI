# AeroVoiceAI

AeroVoiceAI is a browser-based voice assistant. Speak into your microphone and hear the assistant's reply as it is synthesized. The browser uses the same WebSocket protocol in both engine modes. The Node.js backend selects the speech and language-model providers when a client connects.

## Architecture

| Component | Current implementation |
| --- | --- |
| Browser | Next.js 16, React 19, TypeScript, and Tailwind CSS 4. The client uses the browser's microphone and Web Audio APIs for capture and playback. |
| Backend | Express 5 and `ws` share one Node.js HTTP server. `backend/src/server.ts` exposes `GET /api/health` and passes WebSocket connections to `backend/src/orchestrator.ts`. |
| Cloud engines | Deepgram Nova-3 for speech recognition (`en-IN`), Groq's `openai/gpt-oss-20b` for streamed chat completions, and Deepgram Aura (`aura-asteria-en`) for synthesis. The Groq adapter uses the OpenAI SDK against Groq's endpoint. |
| Local engines | A FastAPI service runs Faster-Whisper `small.en` on CUDA in FP16. A separate llama.cpp server provides OpenAI-compatible chat completions. The Docker Compose configuration runs CPU Kokoro TTS with the `af_heart` voice. |
| Document tooling | A separate PDF ingestion script and retrieval worker use Transformers.js embeddings. See [Document ingestion and retrieval](#document-ingestion-and-retrieval). |

`ENGINE_MODE=LOCAL` selects all three local engines. An unset value or any other value selects the cloud engines. Mode selection is server-wide, with no automatic fallback or per-user switch. The active transport is a direct WebSocket. LiveKit-related packages and some older WebRTC UI text remain in the frontend.

### Voice data flow

1. **Capture.** The user clicks **Connect & Allow Mic**. The browser requests echo cancellation, noise suppression, and automatic gain control, then uses a `ScriptProcessorNode` to convert microphone samples to mono, 48 kHz, signed 16-bit PCM. It sends that audio as binary WebSocket messages.
2. **Transcribe.** In cloud mode the STT adapter accumulates finalized Deepgram transcript fragments and emits a turn on `UtteranceEnd`. In local mode Node forwards PCM to the Python service, which buffers roughly two seconds of audio at a time, downsamples to 16 kHz with SciPy, and runs English transcription with voice activity detection. Each batch with nonempty text emits a turn.
3. **Generate.** The orchestrator appends the transcript to that connection's in-memory conversation history, which starts with a system prompt for concise spoken replies. As the LLM streams text, the orchestrator collects the full reply and splits the text into chunks for TTS.
4. **Speak.** The TTS adapter makes sequential requests for those text chunks and streams raw PCM back over the same WebSocket. The browser interprets the reply as mono, 24 kHz, signed 16-bit PCM and schedules each chunk for playback. After synthesis completes, the assistant's reply is saved to the connection's history.

## Run the app

Node.js 24 is recommended for both projects. You'll also need npm and a browser with microphone access. Run the backend and frontend in separate terminals.

### Cloud mode

From the repository root, enter `backend` and install dependencies.

```sh
cd backend
npm ci
```

Create `backend/.env` with your Deepgram and Groq credentials.

```dotenv
ENGINE_MODE=CLOUD
DEEPGRAM_API_KEY=your_deepgram_key
GROQ_API_KEY=your_groq_key
PORT=3001
```

From `backend`, run `npm start`. The start script launches both TypeScript files through `tsx`, but `src/server.ts` is the process that listens for requests and attaches the orchestrator. To check the listener, visit [http://localhost:3001/api/health](http://localhost:3001/api/health). It returns `Server is awake!` without checking provider readiness.

### Frontend for either mode

From the repository root, enter `frontend` and install dependencies.

```sh
cd frontend
npm ci
```

Create `frontend/.env.local` if the backend URL differs from the default shown below.

```dotenv
NEXT_PUBLIC_BACKEND_URL=http://localhost:3001
```

Run `npm run dev` in `frontend`, open [http://localhost:3000](http://localhost:3000), and choose **Connect & Allow Mic**. The browser converts an `http://` backend URL to `ws://`, or `https://` to `wss://`. For access outside localhost, use HTTPS for the frontend and a reachable WSS endpoint for the backend.

### Local mode

Install the backend and frontend dependencies as above. Local mode requires a Python environment compatible with Faster-Whisper, an NVIDIA GPU with compatible CUDA and cuDNN libraries available to CTranslate2, Docker Compose, and a separately obtained llama.cpp server binary and compatible GGUF chat model. Initial dependency, image, and model downloads may require internet access. Start these services on the same host as the Node backend, which uses fixed loopback URLs.

1. **Kokoro TTS on port 5050.** From `backend`, run `docker compose up -d kokoro-tts`. The Compose file maps port 5050 to the container's port 8880. The adapter calls `http://127.0.0.1:5050/v1/audio/speech` and requests raw PCM.
2. **llama.cpp on port 8080.** With the binary on your path, run `llama-server -m path/to/model.gguf --host 127.0.0.1 --port 8080`. The adapter uses `http://127.0.0.1:8080/v1`. Choose the model when launching the server.
3. **Faster-Whisper on port 8000.** From `python-backend`, create and activate a virtual environment, install the service dependencies, and run Uvicorn.

   ```sh
   python -m venv .venv
   ```

   On Windows PowerShell activate it with `.\.venv\Scripts\Activate.ps1`. On Linux use `source .venv/bin/activate`.

   ```sh
   python -m pip install fastapi "uvicorn[standard]" faster-whisper numpy scipy
   python -m uvicorn whisper_server:app --host 127.0.0.1 --port 8000
   ```

   The service loads `small.en` at startup and exposes `ws://127.0.0.1:8000/listen`. The code hardcodes CUDA and FP16.
4. **Node backend.** Set `ENGINE_MODE=LOCAL` in `backend/.env` and retain `PORT=3001` if using the default frontend URL. Start it with `npm start` from `backend` and use the same frontend setup.

## Document ingestion and retrieval

The repository includes `backend/knowledge_base.pdf` and a precomputed `backend/local_vectors.json`. The live voice pipeline does not start the retrieval worker, query PostgreSQL, or add document excerpts to the LLM prompt. Both voice modes can run without `DATABASE_URL`.

- `backend/scripts/ingest.ts` extracts text with `unpdf`, splits it into chunks of about 500 characters, and uses `Xenova/all-MiniLM-L6-v2` via Transformers.js to generate normalized 384-dimensional embeddings. It inserts the chunks into PostgreSQL's `DocumentChunk` table via Prisma and then rewrites `local_vectors.json`.
- `backend/src/pipeline/ragWorker.ts` implements a Node worker-thread message handler. It reads the JSON cache, embeds a text query with the same model, compares vectors using cosine similarity, and returns the best match and its score.

To run ingestion separately, set `DATABASE_URL` in `backend/.env` for a PostgreSQL database that supports `pgvector`, with the `vector` extension available. From `backend`, prepare the schema and generate the Prisma client before running the script.

```sh
npx prisma db push
npx prisma generate
npx tsx scripts/ingest.ts
```

The ingestion script may fetch the embedding model on first use. Each run inserts new rows and overwrites the JSON cache after the inserts complete. Re-running it against the same database can create duplicate chunks.

## Current limitations

- The orchestrator handles one response pipeline at a time per connection and drops turns received while that pipeline is busy. It does not interrupt synthesis or cancel audio already queued in the browser.
- Local recognition uses fixed-size batches, so a long utterance can span multiple turns. The browser uses the deprecated `ScriptProcessorNode` API.
- The interface shows connection status and offers disconnect and mute controls. The audio callback captures the mute state from connection time, so changing the button state does not reliably stop microphone transmission. The backend logs transcripts in both modes and text sent for synthesis in local mode. The frontend has no transcript view.
- Conversation history grows for the lifetime of a connection and is discarded on disconnect. There is no persistence, application-level authentication, or rate limiting on the WebSocket.
- Cloud mode sends microphone audio to Deepgram, conversation text to Groq, and reply text to Deepgram for synthesis. Local mode depends on the configured hardware and local services. The project specifies no measured latency or VRAM targets.

## Roadmap

- Barge-in with generation cancellation and interruption of queued playback.
- A live transcript and token display in the browser.
- Tool and function calling for external systems.
- Dynamic endpointing that adjusts to the conversation.
