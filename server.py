"""
Malli - Phase 2 telephony server (outbound phone calls via Exotel).

Run with:
    uvicorn server:app --reload --port 8000
    (or: python server.py)

Then open http://127.0.0.1:8000/ in a browser to use the "Call Malli" UI.

WHERE EXOTEL CREDENTIALS COME FROM: exclusively from Config (config.py),
which reads EXOTEL_* environment variables from .env. No other module
reads them directly, and they are never logged (see Config.__repr__ and
telephony/exotel_client.py's masking of destination numbers/credentials
in every log line and error message).

Phase 1 (main.py, local mic/speaker CLI) is completely unaffected by this
file and needs none of the Exotel/server environment variables.
"""
from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager

# Windows consoles often default to a non-UTF-8 codepage (e.g. cp1252),
# which cannot encode Telugu script and would crash print()/logging calls.
# (Duplicated from main.py rather than imported, to avoid coupling the two
# entry points - Phase 1 stays untouched.)
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import contacts
from config import Config, ConfigError
from telephony import routes, ws_bridge
from telephony.exotel_client import ExotelClient

logger = logging.getLogger("malli.server")


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="[%(levelname)s] %(message)s",
    )
    # Same rationale as main.py: silence the Gemini SDK's internal
    # recommendation notice, which is not actionable for us.
    logging.getLogger("google_genai").setLevel(logging.ERROR)


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = Config.load()
    config.require_exotel_config()  # fail fast - Phase 1's main.py never calls this
    setup_logging(config.log_level)

    app.state.config = config
    app.state.exotel_client = ExotelClient(
        account_sid=config.exotel_account_sid,
        api_key=config.exotel_api_key,
        api_token=config.exotel_api_token,
        exophone=config.exotel_exophone,
        base_url=config.exotel_base_url,
    )
    # call_sid -> sanitized receiver name, populated by routes.py right
    # after Exotel accepts the call, consumed once by ws_bridge.py when
    # the matching call's "start" event arrives. This is the authoritative
    # name-passthrough mechanism - see telephony/ws_bridge.py's docstring
    # for why a query parameter on StreamUrl alone was NOT reliable (a
    # real test call showed Exotel does not preserve unrecognized query
    # params when it opens the AgentStream WebSocket).
    app.state.pending_call_names = {}

    logger.info("Malli phone-call server started")
    logger.info(
        "Using Gemini model=%s, Sarvam STT model=%s, Sarvam TTS model=%s, "
        "speaker=%s, Exotel base_url=%s, stream sample rate=%d",
        config.gemini_model,
        config.sarvam_stt_model,
        config.sarvam_tts_model,
        config.sarvam_tts_speaker,
        config.exotel_base_url,
        config.exotel_stream_sample_rate,
    )
    yield


app = FastAPI(title="Malli Phone-Call Server", lifespan=lifespan)
app.include_router(routes.router)
app.include_router(ws_bridge.router)
app.include_router(contacts.router)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse("static/index.html")


@app.get("/contacts")
async def contacts_page() -> FileResponse:
    return FileResponse("static/contacts.html")


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """
    Flatten every route's {"error": ..., "message": ...} detail into a
    top-level JSON body (instead of FastAPI's default {"detail": {...}}
    wrapping), so the frontend has one consistent shape to read regardless
    of which check failed.
    """
    detail = exc.detail
    if isinstance(detail, dict) and "error" in detail and "message" in detail:
        return JSONResponse(status_code=exc.status_code, content=detail)
    return JSONResponse(status_code=exc.status_code, content={"error": "http_error", "message": str(detail)})


@app.exception_handler(ConfigError)
async def config_error_handler(request: Request, exc: ConfigError) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={"error": "server_misconfigured", "message": str(exc)},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled server error")
    return JSONResponse(
        status_code=500,
        content={"error": "internal_error", "message": "An unexpected error occurred."},
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
