# inference/app.py
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
import os
import tempfile
import torch
import torch.nn.functional as F
from .config import OUTPUT_DIR, DEVICE
from .model_utils import load_model
from .preprocess import load_audio_as_tensor
from .gradcam_audio import GradCAM
from .visualize import overlay_log_mel_with_cam

# optional: pydub for conversion
try:
    from pydub import AudioSegment
    PYDUB_AVAILABLE = True
except Exception:
    PYDUB_AVAILABLE = False

# ensure output dir exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = FastAPI(title="AASIST Audio Inference with Frontend")

# mount static UI files (you'll create inference/static/)
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
if not os.path.exists(STATIC_DIR):
    os.makedirs(STATIC_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
# mount outputs so browser can fetch gradcam images
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")

# load model once at startup
MODEL, CKPT = load_model()
MODEL.to(DEVICE)
MODEL.eval()
AGC = GradCAM(MODEL)

@app.get("/", response_class=HTMLResponse)
async def index():
    """
    Serves the static UI (static/index.html)
    """
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path, media_type="text/html")
    return HTMLResponse("<h3>Frontend not found. Create static/index.html inside inference/</h3>")

def _convert_to_flac_if_needed(in_path: str) -> str:
    """
    Converts audio to flac if it isn't already a flac.
    Returns path to flac file (could be same as input if already flac).
    This uses pydub which requires ffmpeg present on the system.
    """
    _, ext = os.path.splitext(in_path)
    ext = ext.lower()
    if ext == ".flac":
        return in_path

    if not PYDUB_AVAILABLE:
        raise RuntimeError("pydub is required for conversion but is not installed. pip install pydub and ensure ffmpeg is installed on the system.")

    # load via pydub (it delegates to ffmpeg)
    audio = AudioSegment.from_file(in_path)
    # write to a new temporary flac file
    fd, flac_path = tempfile.mkstemp(suffix=".flac")
    os.close(fd)
    audio.export(flac_path, format="flac")
    return flac_path

@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    """
    Accepts multipart upload (field name 'file'). Converts to flac if needed, runs model, returns JSON:
    { "label": "...", "score": ..., "gradcam_url": "/outputs/..." }
    """
    if not file or not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    # allowed extensions
    _, ext = os.path.splitext(file.filename)
    if ext.lower() not in [".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg"]:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    # save uploaded file to temp
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp_path = tmp.name
            contents = await file.read()
            tmp.write(contents)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {e}")

    flac_path = tmp_path
    converted_tmp = None
    try:
        # convert if not flac
        if not tmp_path.lower().endswith(".flac"):
            try:
                flac_path = _convert_to_flac_if_needed(tmp_path)
                converted_tmp = flac_path if flac_path != tmp_path else None
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Conversion to flac failed: {e}")

        # Preprocess and forward
        wav, log_mel = load_audio_as_tensor(flac_path)
        wav = wav.to(DEVICE)

        with torch.no_grad():
            _, out = MODEL(wav)

        # interpret output: second column is 'fake' logit -> softmax -> probs[:,1]
        probs = F.softmax(out, dim=1)
        fake_prob = float(probs[:, 1].cpu().item())
        
        label = "fake" if fake_prob < 0.5 else "real"

        # Grad-CAM (needs gradients)
        cam = AGC.compute_cam(wav, target_index=1)

        # save overlay image in outputs
        base = os.path.splitext(os.path.basename(file.filename))[0]
        out_img_name = f"{base}_{int(torch.rand(1).item()*1e9)}_gradcam.png"
        out_img_path = os.path.join(OUTPUT_DIR, out_img_name)
        overlay_log_mel_with_cam(log_mel, cam, out_path=out_img_path)

        # create absolute URL to gradcam so UI can fetch it
        # use request.url_for not available here because static mount, so return path under /outputs/
        gradcam_url = request.base_url._url.rstrip("/") + f"/outputs/{out_img_name}"

        return JSONResponse({"label": label, "score": float(fake_prob), "gradcam_url": gradcam_url})
    finally:
        # cleanup temp files
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        # if conversion created a new flac temp, remove it
        try:
            if converted_tmp and os.path.exists(converted_tmp) and converted_tmp != tmp_path:
                os.remove(converted_tmp)
        except Exception:
            pass
