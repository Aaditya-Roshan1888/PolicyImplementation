"""PolicyGuardAI local API.

Start it (from the project folder):
    venv311\\Scripts\\python -m uvicorn api.app:app --port 8000
then open http://127.0.0.1:8000 for the upload page,
or http://127.0.0.1:8000/docs for the interactive API docs.

POST /analyze  (multipart form, every field optional, send at least one)
    text   : a sentence or a meme caption
    image  : picture or meme (caption read with OCR if text is empty)
    audio  : wav / mp3 / m4a / ogg / flac ...
    video  : mp4 / mov / webm / mkv ...
Returns hate probabilities per modality plus one combined score.
"""

import os
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from api.scoring import Analyzer, save_upload

PROJECT_DIR = Path(__file__).resolve().parents[1]
STATIC_DIR = PROJECT_DIR / "static"
MAX_UPLOAD_MB = 200

app = FastAPI(title="PolicyGuardAI", version="1.0",
              description="Hate detection for text, images, memes, audio and video.")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
analyzer = Analyzer()


@app.middleware("http")
async def no_cache(request, call_next):
    # always send the newest page, script and styles (avoids a stale cached script)
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "reliability_weights": analyzer.weights}


async def _save(upload):
    if upload is None or not upload.filename:
        return None
    data = await upload.read()
    if not data:
        return None
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"{upload.filename} is larger than {MAX_UPLOAD_MB} MB")
    return save_upload(data, Path(upload.filename).suffix or ".bin")


@app.post("/analyze")
async def analyze(text: str = Form(None),
                  image: UploadFile = File(None),
                  audio: UploadFile = File(None),
                  video: UploadFile = File(None),
                  explain: bool = Form(True)):
    paths = {"image_path": await _save(image), "audio_path": await _save(audio),
             "video_path": await _save(video)}
    if not (text and text.strip()) and not any(paths.values()):
        raise HTTPException(400, "Send at least one of: text, image, audio, video.")
    start = time.time()
    try:
        result = await run_in_threadpool(analyzer.analyze, text=text, explain=explain, **paths)
    except Exception as e:  # noqa: BLE001 - report a readable error to the page
        raise HTTPException(422, f"Could not analyse the input: {e}") from e
    finally:
        for p in paths.values():
            if p:
                try:
                    os.remove(p)
                except OSError:
                    pass
    result["seconds"] = round(time.time() - start, 2)
    return result
