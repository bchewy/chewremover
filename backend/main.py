"""
FastAPI backend for watermark removal.
"""

import os
import uuid
import time
from pathlib import Path
from typing import Optional
from collections import defaultdict

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

import cv2
import numpy as np

# Import inpainting functions from local module
from inpaint import (
    detect_auto,
    detect_corners,
    detect_text,
    create_region_mask,
    inpaint_image,
    openai_image_edit,
    LAMA_AVAILABLE,
)

app = FastAPI(title="Chewremover API", version="1.0.0")

# ============ Rate Limiting for GPT Image ============
# 5 requests per IP every 6 hours
GPT_RATE_LIMIT = 5
GPT_RATE_WINDOW = 6 * 60 * 60  # 6 hours in seconds

# In-memory store: {ip: {"count": int, "window_start": float}}
gpt_rate_limits: dict = defaultdict(lambda: {"count": 0, "window_start": 0.0})


def get_client_ip(request: Request) -> str:
    """Extract client IP from request, handling proxies."""
    # Check for forwarded headers (common with reverse proxies)
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        # Take the first IP in the chain (original client)
        return forwarded.split(",")[0].strip()

    real_ip = request.headers.get("x-real-ip")
    if real_ip:
        return real_ip.strip()

    # Fall back to direct client
    return request.client.host if request.client else "unknown"


def check_gpt_rate_limit(ip: str) -> tuple[bool, int, int]:
    """
    Check if IP is within rate limit for GPT Image.
    Returns: (allowed, remaining, reset_in_seconds)
    """
    now = time.time()
    data = gpt_rate_limits[ip]

    # Reset window if expired
    if now - data["window_start"] >= GPT_RATE_WINDOW:
        data["count"] = 0
        data["window_start"] = now

    remaining = GPT_RATE_LIMIT - data["count"]
    reset_in = int(GPT_RATE_WINDOW - (now - data["window_start"]))

    if data["count"] >= GPT_RATE_LIMIT:
        return False, 0, reset_in

    return True, remaining, reset_in


def increment_gpt_rate_limit(ip: str):
    """Increment the request count for an IP."""
    now = time.time()
    data = gpt_rate_limits[ip]

    # Reset window if expired
    if now - data["window_start"] >= GPT_RATE_WINDOW:
        data["count"] = 1
        data["window_start"] = now
    else:
        data["count"] += 1

# CORS middleware for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Uploads directory
UPLOADS_DIR = Path(__file__).parent / "uploads"
UPLOADS_DIR.mkdir(exist_ok=True)

# Max file size (16MB)
MAX_FILE_SIZE = 16 * 1024 * 1024

# Allowed extensions
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}


def get_extension(filename: str) -> str:
    """Get file extension from filename."""
    ext = Path(filename).suffix.lower()
    return ext if ext else ".png"


def cleanup_old_files(max_files: int = 200, max_age_hours: int = 24):
    """Remove old files from uploads directory."""
    cutoff = time.time() - (max_age_hours * 3600)
    files = list(UPLOADS_DIR.glob("*"))

    # Sort by modification time, newest first
    files.sort(key=lambda f: f.stat().st_mtime, reverse=True)

    for i, f in enumerate(files):
        if i >= max_files or f.stat().st_mtime < cutoff:
            try:
                f.unlink()
            except Exception:
                pass


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "lama_available": LAMA_AVAILABLE,
    }


@app.get("/rate-limit")
async def get_rate_limit_status(request: Request):
    """Get GPT Image rate limit status for current IP."""
    ip = get_client_ip(request)
    allowed, remaining, reset_in = check_gpt_rate_limit(ip)

    return JSONResponse({
        "limit": GPT_RATE_LIMIT,
        "remaining": remaining,
        "reset_in_seconds": reset_in,
        "reset_in_hours": round(reset_in / 3600, 1),
    })


@app.post("/process")
async def process_image(
    request: Request,
    image: UploadFile = File(...),
    mode: str = Form("auto"),
    region: Optional[str] = Form(None),
    engine: str = Form("inpaint"),
):
    """
    Process an image to remove watermarks.

    Args:
        request: The HTTP request (for IP extraction)
        image: The image file to process
        mode: Detection mode - "auto", "corners", "text", or "region"
        region: Region specification for "region" mode (x,y,width,height)
        engine: Cleanup engine - "inpaint" (local) or "gpt-image" (OpenAI)

    Returns:
        JSON with URLs to original and cleaned images
    """
    # Check rate limit for GPT Image
    client_ip = get_client_ip(request)
    gpt_remaining = None

    if engine == "gpt-image":
        allowed, remaining, reset_in = check_gpt_rate_limit(client_ip)
        if not allowed:
            hours = round(reset_in / 3600, 1)
            raise HTTPException(
                status_code=429,
                detail=f"GPT Image rate limit exceeded. Resets in {hours} hours. Try LaMa Inpaint instead!"
            )
        gpt_remaining = remaining

    # Validate file size
    contents = await image.read()
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File too large (max 16MB)")

    # Validate extension
    ext = get_extension(image.filename or "image.png")
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported file type")

    # Cleanup old uploads
    cleanup_old_files()

    # Generate unique filenames
    file_id = uuid.uuid4().hex[:8]
    original_name = f"{file_id}_original{ext}"
    cleaned_name = f"{file_id}_cleaned{ext}"

    original_path = UPLOADS_DIR / original_name
    cleaned_path = UPLOADS_DIR / cleaned_name

    try:
        # Save uploaded file
        with open(original_path, "wb") as f:
            f.write(contents)

        # Load image with OpenCV
        img_array = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode image")

        # Generate mask based on mode
        if mode == "auto":
            mask = detect_auto(img, corner_size=100, verbose=True)
        elif mode == "corners":
            mask = detect_corners(img, corner_size=100)
        elif mode == "text":
            mask = detect_text(img, verbose=True)
        elif mode == "region":
            if not region:
                raise HTTPException(
                    status_code=400,
                    detail="Region required for region mode"
                )
            mask = create_region_mask(img, region)
        else:
            mask = detect_auto(img, corner_size=100, verbose=True)

        # Perform inpainting
        if engine == "gpt-image":
            result = openai_image_edit(img, mask, verbose=True)
            # Increment rate limit after successful GPT Image use
            increment_gpt_rate_limit(client_ip)
            _, gpt_remaining, gpt_reset = check_gpt_rate_limit(client_ip)
        else:
            result = inpaint_image(img, mask, use_lama=True, verbose=True)

        # Save result
        cv2.imwrite(str(cleaned_path), result)

        response_data = {
            "success": True,
            "original": f"/uploads/{original_name}",
            "cleaned": f"/uploads/{cleaned_name}",
            "mode": mode,
            "engine": engine,
        }

        # Include rate limit info for GPT Image
        if engine == "gpt-image":
            response_data["gpt_remaining"] = gpt_remaining
            response_data["gpt_reset_hours"] = round(gpt_reset / 3600, 1)

        return JSONResponse(response_data)

    except HTTPException:
        raise
    except Exception as e:
        # Clean up on error
        if original_path.exists():
            original_path.unlink()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/uploads/{filename}")
async def serve_upload(filename: str):
    """Serve uploaded files."""
    file_path = UPLOADS_DIR / filename

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    # Validate the file is within uploads directory (prevent path traversal)
    try:
        file_path.resolve().relative_to(UPLOADS_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="Access denied")

    return FileResponse(file_path)


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
