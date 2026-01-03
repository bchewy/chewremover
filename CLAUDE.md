# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build and Development Commands

### Frontend (Next.js)
```bash
npm install          # Install dependencies
npm run dev          # Development server at http://localhost:3000
npm run build        # Production build
npm run lint         # Run ESLint
```

### Backend (FastAPI)
```bash
cd backend
pip install -r requirements.txt     # Install dependencies
pip install pytesseract             # Optional: OCR text detection
./run.sh                            # Development server at http://localhost:8000
# Or: uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Full Stack (Docker Compose)
```bash
docker-compose up    # Frontend: 3000, Backend: 8001
```

## Architecture

This is a Next.js + FastAPI watermark removal application with AI-powered detection and inpainting.

### Frontend (`app/`)
- `app/page.tsx` - Main UI: image upload, canvas drawing for region selection, before/after comparison slider
- `app/api/process/route.ts` - Proxies POST requests to FastAPI backend
- `app/api/uploads/[...path]/route.ts` - Proxies image serving from backend

### Backend (`backend/`)
- `main.py` - FastAPI server with `/process`, `/health`, `/uploads/` endpoints
- `inpaint.py` - Core watermark detection and inpainting engine (1400+ lines)

### Detection Modes (`inpaint.py`)
- `auto` - Combines corner + text detection; adds permissive corner overlay pass when mask is tiny
- `corners` - Edge detection in corner regions
- `text` - OCR (pytesseract) when available, morphological detection fallback
- `region` - User-supplied rectangle (x,y,width,height)
- `ai` - OpenAI vision API for hard-to-find watermarks (requires `OPENAI_API_KEY`)

### Inpainting Pipeline
1. **LaMa** (`simple-lama-inpainting`) - Preferred when installed
2. **OpenCV fallback** - Blended 50/50 TELEA + Navier-Stokes
3. **OpenAI GPT Image** - External API option with color matching and seamless blending

### Processing Flow
1. User uploads image → Frontend validates (type, size <16MB)
2. User selects detection mode or draws region
3. `POST /api/process` → proxied to backend
4. Backend generates mask based on mode → inpaints → saves result
5. Frontend displays before/after comparison

## Environment Variables

### Backend
- `OPENAI_API_KEY` - Required for AI detection and GPT Image engine
- `OPENAI_MODEL` - Vision model for detection (default: gpt-5.2)
- `OPENAI_IMAGE_MODEL` - Image edit model (default: gpt-image-1)
- `OPENAI_IMAGE_CROP` - Crop to mask region before sending (default: true)
- `OPENAI_IMAGE_CONTEXT` - Context pixels around mask (default: auto, min 150px)
- `OPENAI_IMAGE_DILATE` - Mask dilation in pixels (default: 6)
- `OPENAI_COLOR_MATCH` - LAB color histogram matching (default: true)
- `OPENAI_SEAMLESS_BLEND` - Poisson seamless cloning (default: true)
- `OPENAI_DIVERGENCE_THRESHOLD` - Max color divergence 0-1 (default: 0.4)
- `OPENAI_FALLBACK_ON_DIVERGE` - Fallback to local inpainting on divergence (default: true)

### Frontend
- `BACKEND_URL` - Backend API URL (default: http://localhost:8001 for docker-compose)

## Key Files

| File | Purpose |
|------|---------|
| `app/page.tsx` | Main UI component (24KB) - all user interactions |
| `backend/inpaint.py` | Detection algorithms + inpainting logic |
| `backend/main.py` | FastAPI endpoints and file handling |
| `docker-compose.yml` | Multi-container orchestration |
