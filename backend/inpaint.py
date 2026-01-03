#!/usr/bin/env python3
"""
Watermark removal using LaMa inpainting.
Supports auto-detection, corner removal, text detection, and manual regions.
"""

import argparse
import base64
import sys
import os
import json
import re
import uuid
import urllib.request
import urllib.error
from pathlib import Path

import cv2
import numpy as np

# Try to import simple_lama_inpainting, fall back to OpenCV inpainting
try:
    from simple_lama_inpainting import SimpleLama
    LAMA_AVAILABLE = True
except ImportError:
    LAMA_AVAILABLE = False

# Try to import pytesseract for OCR-based text detection
try:
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False


def log(msg, verbose=False):
    """Print message if verbose mode is enabled."""
    if verbose:
        print(f"[inpaint] {msg}", file=sys.stderr)


def detect_corners(image, corner_size=100):
    """
    Detect potential watermarks in corners of the image.
    Returns a mask of areas to inpaint.
    """
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    # Define corner regions
    corners = [
        (0, 0, corner_size, corner_size),  # top-left
        (w - corner_size, 0, w, corner_size),  # top-right
        (0, h - corner_size, corner_size, h),  # bottom-left
        (w - corner_size, h - corner_size, w, h),  # bottom-right
    ]

    for x1, y1, x2, y2 in corners:
        corner = image[y1:y2, x1:x2]
        corner_mask = detect_watermark_region(corner)
        if corner_mask is not None and np.any(corner_mask):
            mask[y1:y2, x1:x2] = corner_mask

    return mask


def detect_watermark_region(region):
    """
    Detect watermark in a region using edge detection and thresholding.
    Works well for logos and semi-transparent overlays.
    """
    if region is None or region.size == 0:
        return None

    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) if len(region.shape) == 3 else region

    # Edge detection
    edges = cv2.Canny(gray, 50, 150)

    # Dilate to connect nearby edges
    kernel = np.ones((5, 5), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=2)

    # Find contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Create mask from significant contours
    mask = np.zeros(gray.shape, dtype=np.uint8)
    min_area = gray.shape[0] * gray.shape[1] * 0.01  # At least 1% of region

    for contour in contours:
        area = cv2.contourArea(contour)
        if area > min_area:
            cv2.drawContours(mask, [contour], -1, 255, -1)

    # Dilate mask to ensure full coverage
    mask = cv2.dilate(mask, kernel, iterations=3)

    return mask


def detect_text(image, verbose=False):
    """
    Detect text watermarks using OCR (pytesseract) for accurate text detection.
    Falls back to morphological detection if OCR unavailable.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    h, w = gray.shape
    mask = np.zeros((h, w), dtype=np.uint8)

    if OCR_AVAILABLE:
        log("Using OCR (Tesseract) for text detection", verbose)

        # Preprocess for better OCR - try multiple approaches
        preprocessed_images = []

        # Original grayscale
        preprocessed_images.append(gray)

        # Enhanced contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        preprocessed_images.append(enhanced)

        # Inverted (for light text on dark background)
        inverted = cv2.bitwise_not(gray)
        preprocessed_images.append(inverted)

        # Binary threshold variations
        _, thresh1 = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
        preprocessed_images.append(thresh1)
        _, thresh2 = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)
        preprocessed_images.append(thresh2)

        detected_boxes = []

        for img in preprocessed_images:
            try:
                # Get bounding boxes for detected text
                data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)

                n_boxes = len(data['text'])
                for i in range(n_boxes):
                    text = data['text'][i].strip()
                    conf = int(data['conf'][i]) if data['conf'][i] != '-1' else 0

                    # Filter: confidence > 30 and actual text content
                    if conf > 30 and len(text) > 1:
                        x, y, bw, bh = data['left'][i], data['top'][i], data['width'][i], data['height'][i]

                        # Check if this looks like a watermark word
                        text_upper = text.upper()
                        watermark_keywords = ['SAMPLE', 'WATERMARK', 'PREVIEW', 'DRAFT', 'COPY',
                                            'STOCK', 'PHOTO', 'IMAGE', 'SHUTTERSTOCK', 'GETTY',
                                            'ADOBE', 'GENERATED', 'AI', 'DEMO', 'TRIAL']

                        is_watermark = any(kw in text_upper for kw in watermark_keywords)

                        # Also detect any semi-transparent repeated text
                        if is_watermark or (bw > 30 and bh > 10):
                            # Expand bounding box slightly
                            padding = 5
                            x1 = max(0, x - padding)
                            y1 = max(0, y - padding)
                            x2 = min(w, x + bw + padding)
                            y2 = min(h, y + bh + padding)
                            detected_boxes.append((x1, y1, x2, y2, text, conf))

            except Exception as e:
                log(f"OCR pass failed: {e}", verbose)
                continue

        # Draw all detected text regions on mask
        for (x1, y1, x2, y2, text, conf) in detected_boxes:
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
            log(f"  Found text: '{text}' (conf: {conf}) at ({x1},{y1})-({x2},{y2})", verbose)

        # If OCR found text, dilate to ensure full coverage
        if np.any(mask):
            kernel = np.ones((10, 10), np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=2)
            log(f"OCR detected {len(detected_boxes)} text regions", verbose)
        else:
            log("OCR found no text, falling back to morphological detection", verbose)
            mask = detect_text_morphological(image)
    else:
        log("OCR not available, using morphological detection", verbose)
        mask = detect_text_morphological(image)

    return mask


def detect_text_morphological(image):
    """
    Fallback text detection using morphological operations.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    # Threshold to find light/dark text
    _, thresh_light = cv2.threshold(blurred, 200, 255, cv2.THRESH_BINARY)
    _, thresh_dark = cv2.threshold(blurred, 50, 255, cv2.THRESH_BINARY_INV)

    # Adaptive thresholding helps with low-contrast text
    adaptive = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 31, -5
    )
    adaptive_inv = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 5
    )

    # Otsu thresholding as another signal
    _, thresh_otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh_otsu_inv = cv2.bitwise_not(thresh_otsu)

    # Combine signals
    text_mask = cv2.bitwise_or(thresh_light, thresh_dark)
    text_mask = cv2.bitwise_or(text_mask, adaptive)
    text_mask = cv2.bitwise_or(text_mask, adaptive_inv)
    text_mask = cv2.bitwise_or(text_mask, thresh_otsu)
    text_mask = cv2.bitwise_or(text_mask, thresh_otsu_inv)

    # Morphological operations to connect text characters
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))

    # Connect horizontally (text lines)
    connected = cv2.morphologyEx(text_mask, cv2.MORPH_CLOSE, kernel_h)
    connected = cv2.morphologyEx(connected, cv2.MORPH_CLOSE, kernel_v)

    # Find contours
    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter for text-like aspect ratios
    mask = np.zeros(gray.shape, dtype=np.uint8)
    h, w = gray.shape

    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        aspect = cw / max(ch, 1)
        area = cw * ch

        # Text usually has wide aspect ratio and moderate size
        if 2 < aspect < 30 and 100 < area < (w * h * 0.1):
            cv2.rectangle(mask, (x, y), (x + cw, y + ch), 255, -1)

    # Dilate to ensure full coverage
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)

    return mask


def _extract_response_text(data):
    text = data.get("output_text")
    if text:
        return text

    for item in data.get("output", []):
        for content in item.get("content", []):
            if content.get("type") in {"output_text", "text"} and content.get("text"):
                return content.get("text")

    return None


def _parse_ai_boxes(text, image_shape, verbose=False):
    if not text:
        return []

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            log("AI response was not valid JSON", verbose)
            return []
        try:
            data = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            log("AI response JSON parse failed", verbose)
            return []

    boxes = data.get("boxes", [])
    if not isinstance(boxes, list):
        return []

    height, width = image_shape[:2]
    parsed = []

    for box in boxes:
        if not isinstance(box, dict):
            continue

        x = box.get("x")
        y = box.get("y")
        w = box.get("width")
        h = box.get("height")
        confidence = box.get("confidence", 1.0)

        try:
            x = float(x)
            y = float(y)
            w = float(w)
            h = float(h)
            confidence = float(confidence)
        except (TypeError, ValueError):
            continue

        if confidence < 0.3:
            continue

        if 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1:
            x *= width
            y *= height
            w *= width
            h *= height

        x = max(0, min(int(x), width - 1))
        y = max(0, min(int(y), height - 1))
        w = max(1, min(int(w), width - x))
        h = max(1, min(int(h), height - y))

        parsed.append({"x": x, "y": y, "width": w, "height": h})

    return parsed


def detect_ai(image, model=None, verbose=False):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        log("OPENAI_API_KEY not set; skipping AI detection", verbose)
        return None

    model = model or os.getenv("OPENAI_MODEL", "gpt-5.2")
    max_boxes = int(os.getenv("OPENAI_MAX_BOXES", "5"))

    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        log("Failed to encode image for AI detection", verbose)
        return None

    b64 = base64.b64encode(buffer).decode("utf-8")

    prompt = (
        "Find watermark or overlay marks in the image. "
        "Return strict JSON with a 'boxes' array of objects: "
        "{x,y,width,height,confidence} in pixel coordinates. "
        "Only include likely watermark overlays; avoid the main subject. "
        "If none, return an empty array."
    )

    payload = {
        "model": model,
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}
                ]
            }
        ],
        "max_output_tokens": 300,
        "temperature": 0.1,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "watermark_boxes",
                "schema": {
                    "type": "object",
                    "properties": {
                        "boxes": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "x": {"type": "number"},
                                    "y": {"type": "number"},
                                    "width": {"type": "number"},
                                    "height": {"type": "number"},
                                    "confidence": {"type": "number"}
                                },
                                "required": ["x", "y", "width", "height"]
                            }
                        }
                    },
                    "required": ["boxes"]
                },
                "strict": True
            }
        }
    }

    req = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        log(f"AI detection request failed: {e}", verbose)
        return None

    text = _extract_response_text(data)
    if verbose and text:
        log(f"AI response text: {text}", verbose)

    boxes = _parse_ai_boxes(text, image.shape, verbose=verbose)
    if not boxes:
        return None

    if len(boxes) > max_boxes:
        boxes = boxes[:max_boxes]

    return boxes


def _encode_png(image, verbose=False):
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        log("Failed to encode PNG", verbose)
        return None
    return buffer.tobytes()


def _mask_to_alpha_png(mask, verbose=False):
    """
    Convert mask to RGBA PNG for OpenAI image edit API.
    OpenAI expects: transparent (alpha=0) = areas to EDIT
                    opaque (alpha=255) = areas to KEEP
    """
    if mask is None:
        return None
    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    # Transparent where we want edits (mask=255), opaque where we keep original
    alpha = 255 - binary
    rgba = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    rgba[..., 3] = alpha
    return _encode_png(rgba, verbose=verbose)


def _image_to_rgba_png(image, mask, verbose=False):
    """
    Convert image to RGBA PNG, embedding mask as alpha for OpenAI.
    This provides the original image content WITH transparency in edit regions.
    """
    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    alpha = 255 - binary  # Transparent where mask is set

    # Convert BGR to RGB
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    rgba = np.zeros((image.shape[0], image.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = alpha

    return _encode_png(rgba, verbose=verbose)


def _expand_mask(mask, dilation):
    if dilation <= 0:
        return mask
    kernel = np.ones((dilation, dilation), np.uint8)
    return cv2.dilate(mask, kernel, iterations=1)


def _color_match_region(source, target, mask, verbose=False):
    """
    Match the color statistics of the source (edited) region to the target (original)
    surrounding context. Uses LAB color space for perceptually uniform matching.
    """
    if source is None or target is None or mask is None:
        return source

    # Ensure all inputs have matching dimensions
    target_h, target_w = target.shape[:2]

    if source.shape[:2] != (target_h, target_w):
        source = cv2.resize(source, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    if mask.shape[:2] != (target_h, target_w):
        mask = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

    # Create inverted mask for the surrounding context
    _, binary_mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    context_mask = cv2.bitwise_not(binary_mask)

    # Erode context mask to get a band around the edit region
    kernel = np.ones((15, 15), np.uint8)
    context_band = cv2.erode(context_mask, kernel, iterations=2)
    context_band = cv2.bitwise_and(context_band, context_mask)

    # Also dilate the mask slightly to get the edge region
    edge_mask = cv2.dilate(binary_mask, kernel, iterations=1)
    edge_mask = cv2.bitwise_and(edge_mask, context_mask)
    context_band = cv2.bitwise_or(context_band, edge_mask)

    if np.count_nonzero(context_band) < 100:
        # Not enough context, use the entire non-masked area
        context_band = context_mask

    # Convert to LAB color space
    source_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
    target_lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Get statistics from the masked region in source and context in target
    src_pixels = source_lab[binary_mask > 0]
    ctx_pixels = target_lab[context_band > 0]

    if len(src_pixels) == 0 or len(ctx_pixels) == 0:
        return source

    # Compute mean and std for each channel
    src_mean = np.mean(src_pixels, axis=0)
    src_std = np.std(src_pixels, axis=0) + 1e-6
    ctx_mean = np.mean(ctx_pixels, axis=0)
    ctx_std = np.std(ctx_pixels, axis=0) + 1e-6

    # Apply color transfer only to the masked region
    result_lab = source_lab.copy()
    for i in range(3):
        channel = result_lab[..., i]
        # Normalize, scale, and shift
        channel[binary_mask > 0] = (
            (channel[binary_mask > 0] - src_mean[i]) * (ctx_std[i] / src_std[i]) + ctx_mean[i]
        )
        result_lab[..., i] = np.clip(channel, 0, 255)

    result = cv2.cvtColor(result_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return result


def _seamless_clone_region(original, edited, mask, verbose=False):
    """
    Use OpenCV seamless cloning (Poisson blending) for natural compositing.
    This makes the edited region blend naturally with the original.
    """
    if original is None or edited is None or mask is None:
        return edited

    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    # Ensure same size
    if edited.shape[:2] != original.shape[:2]:
        edited = cv2.resize(edited, (original.shape[1], original.shape[0]),
                            interpolation=cv2.INTER_LINEAR)
    if mask.shape[:2] != original.shape[:2]:
        mask = cv2.resize(mask, (original.shape[1], original.shape[0]),
                          interpolation=cv2.INTER_NEAREST)

    # Find the center of the mask for seamless cloning
    coords = cv2.findNonZero(mask)
    if coords is None:
        return edited

    x, y, w, h = cv2.boundingRect(coords)
    center = (x + w // 2, y + h // 2)

    # Ensure mask is valid (non-zero, proper shape)
    _, binary_mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)

    # Dilate mask slightly for better blending
    kernel = np.ones((3, 3), np.uint8)
    binary_mask = cv2.dilate(binary_mask, kernel, iterations=1)

    try:
        # Use MIXED_CLONE for texture-preserving blend
        result = cv2.seamlessClone(edited, original, binary_mask, center, cv2.MIXED_CLONE)
        return result
    except cv2.error as e:
        log(f"Seamless clone failed: {e}, using alpha blend fallback", verbose)
        return edited


def _compute_color_divergence(original, edited, mask, verbose=False):
    """
    Compute how much the edited region's colors diverge from the original context.
    Returns a score from 0 (identical) to 1 (completely different).
    """
    if original is None or edited is None or mask is None:
        return 0.0

    # Ensure all inputs have matching dimensions
    orig_h, orig_w = original.shape[:2]

    if edited.shape[:2] != (orig_h, orig_w):
        edited = cv2.resize(edited, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    if mask.shape[:2] != (orig_h, orig_w):
        mask = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

    _, binary_mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)

    # Get context around the mask
    kernel = np.ones((25, 25), np.uint8)
    dilated = cv2.dilate(binary_mask, kernel, iterations=2)
    context_mask = cv2.bitwise_and(dilated, cv2.bitwise_not(binary_mask))

    if np.count_nonzero(context_mask) < 50:
        return 0.0

    # Compare histograms in the context region between original and edited
    original_hsv = cv2.cvtColor(original, cv2.COLOR_BGR2HSV)
    edited_hsv = cv2.cvtColor(edited, cv2.COLOR_BGR2HSV)

    # Compute histograms for H and S channels in context region
    h_bins, s_bins = 30, 32
    hist_original = cv2.calcHist([original_hsv], [0, 1], context_mask,
                                  [h_bins, s_bins], [0, 180, 0, 256])
    hist_edited = cv2.calcHist([edited_hsv], [0, 1], context_mask,
                                [h_bins, s_bins], [0, 180, 0, 256])

    # Normalize histograms
    cv2.normalize(hist_original, hist_original, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(hist_edited, hist_edited, 0, 1, cv2.NORM_MINMAX)

    # Compare using correlation (1 = identical, 0 = no correlation, -1 = inverse)
    correlation = cv2.compareHist(hist_original, hist_edited, cv2.HISTCMP_CORREL)

    # Convert to divergence score (0 = identical, 1 = completely different)
    divergence = 1.0 - max(0.0, correlation)

    log(f"Color divergence score: {divergence:.3f} (correlation: {correlation:.3f})", verbose)
    return divergence


def _multipart_encode(fields, files):
    boundary = f"----WatermarkRemoverBoundary{uuid.uuid4().hex}"
    lines = []

    for name, value in fields.items():
        lines.extend([
            f"--{boundary}",
            f'Content-Disposition: form-data; name="{name}"',
            "",
            str(value)
        ])

    for name, (filename, content_type, data) in files.items():
        lines.extend([
            f"--{boundary}",
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"',
            f"Content-Type: {content_type}",
            "",
            data
        ])

    lines.append(f"--{boundary}--")
    body = b""
    for item in lines:
        if isinstance(item, bytes):
            body += item + b"\r\n"
        else:
            body += item.encode("utf-8") + b"\r\n"

    content_type = f"multipart/form-data; boundary={boundary}"
    return content_type, body


def _parse_image_size(value):
    if not value:
        return None
    parts = value.lower().split("x")
    if len(parts) != 2:
        return None
    try:
        width = int(parts[0].strip())
        height = int(parts[1].strip())
    except ValueError:
        return None
    if width <= 0 or height <= 0:
        return None
    return width, height


def _resize_for_openai(image, mask, target_size=None, max_edge=None, verbose=False):
    height, width = image.shape[:2]

    if target_size:
        target_w, target_h = target_size
        aspect = width / height
        target_aspect = target_w / target_h
        if abs(aspect - target_aspect) > 0.01:
            log("OPENAI_IMAGE_SIZE aspect ratio mismatch; ignoring size override", verbose)
        else:
            image_resized = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)
            mask_resized = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
            return image_resized, mask_resized, (width, height)

    if max_edge and max(width, height) > max_edge:
        scale = max_edge / float(max(width, height))
        target_w = max(1, int(round(width * scale)))
        target_h = max(1, int(round(height * scale)))
        image_resized = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)
        mask_resized = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        log(f"Downscaled for OpenAI: {width}x{height} -> {target_w}x{target_h}", verbose)
        return image_resized, mask_resized, (width, height)

    return image, mask, None


def _crop_for_mask(image, mask, context, min_context=150):
    """
    Crop image and mask around the masked region with generous context.
    More context = better color/texture matching from GPT.
    """
    coords = cv2.findNonZero(mask)
    if coords is None:
        return image, mask, (0, 0, image.shape[1], image.shape[0])

    x, y, w, h = cv2.boundingRect(coords)

    # Use at least min_context or 1.5x the mask dimensions, whichever is larger
    auto_context = max(min_context, int(max(w, h) * 1.5))
    pad = max(auto_context, int(context))

    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(image.shape[1], x + w + pad)
    y2 = min(image.shape[0], y + h + pad)

    return image[y1:y2, x1:x2], mask[y1:y2, x1:x2], (x1, y1, x2, y2)


def _openai_edit_request(image, mask, model, prompt, size, verbose=False):
    # Option to embed mask as alpha in image (often works better)
    use_embedded_alpha = os.getenv("OPENAI_EMBEDDED_ALPHA", "true").lower() in {"1", "true", "yes"}

    if use_embedded_alpha:
        # Embed mask as transparency in the image itself
        image_bytes = _image_to_rgba_png(image, mask, verbose=verbose)
        mask_bytes = None
        log("Using embedded alpha mode (mask in image transparency)", verbose)
    else:
        # Send separate image and mask files
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_bytes = _encode_png(image_rgb, verbose=verbose)
        mask_bytes = _mask_to_alpha_png(mask, verbose=verbose)
        log("Using separate mask mode", verbose)

    if image_bytes is None:
        raise RuntimeError("Failed to encode image for OpenAI image edit")

    # Debug: save what we're sending to OpenAI
    if os.getenv("OPENAI_DEBUG_SAVE", "").lower() in {"1", "true", "yes"}:
        debug_dir = "/tmp/openai_debug"
        os.makedirs(debug_dir, exist_ok=True)
        cv2.imwrite(f"{debug_dir}/sent_image.png", image)
        cv2.imwrite(f"{debug_dir}/sent_mask.png", mask)
        log(f"Debug images saved to {debug_dir}/", verbose)

    fields = {
        "model": model,
        "prompt": prompt
    }
    if size:
        fields["size"] = size

    files = {"image": ("image.png", "image/png", image_bytes)}
    if mask_bytes:
        files["mask"] = ("mask.png", "image/png", mask_bytes)

    content_type, body = _multipart_encode(fields, files)

    req = urllib.request.Request(
        "https://api.openai.com/v1/images/edits",
        data=body,
        headers={
            "Content-Type": content_type,
            "Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"OpenAI image edit request failed: {error_body}") from e
    except Exception as e:
        raise RuntimeError(f"OpenAI image edit request failed: {e}") from e

    if not isinstance(data, dict) or "data" not in data or not data["data"]:
        raise RuntimeError("OpenAI image edit returned no data")

    entry = data["data"][0]
    if "b64_json" in entry:
        image_data = base64.b64decode(entry["b64_json"])
    elif "url" in entry:
        with urllib.request.urlopen(entry["url"], timeout=60) as resp:
            image_data = resp.read()
    else:
        raise RuntimeError("OpenAI image edit returned unexpected response format")

    result = cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_COLOR)
    if result is None:
        raise RuntimeError("Failed to decode OpenAI image edit result")

    # Debug: save GPT result
    if os.getenv("OPENAI_DEBUG_SAVE", "").lower() in {"1", "true", "yes"}:
        debug_dir = "/tmp/openai_debug"
        cv2.imwrite(f"{debug_dir}/gpt_result.png", result)
        log(f"GPT result saved to {debug_dir}/gpt_result.png", verbose)

    return result


def _blend_with_mask(original, edited, mask, feather=0):
    if original is None or edited is None or mask is None:
        return edited

    orig_h, orig_w = original.shape[:2]
    if edited.shape[:2] != (orig_h, orig_w):
        edited = cv2.resize(edited, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    if mask.shape[:2] != (orig_h, orig_w):
        mask = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    alpha = mask.astype(np.float32) / 255.0
    if feather > 0:
        kernel = 2 * feather + 1
        alpha = cv2.GaussianBlur(alpha, (kernel, kernel), 0)
        alpha = np.clip(alpha, 0.0, 1.0)

    alpha = alpha[..., None]
    blended = edited.astype(np.float32) * alpha + original.astype(np.float32) * (1 - alpha)
    return blended.astype(np.uint8)


def openai_image_edit(image, mask, model=None, prompt=None, verbose=False):
    """
    Remove watermark using OpenAI's image edit API with robust color preservation.

    Key improvements:
    1. Generous context around mask (min 150px or 1.5x mask size)
    2. Color histogram matching to match edited region to original context
    3. Poisson (seamless) blending for natural compositing
    4. Divergence detection with auto-fallback to local inpainting
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set for OpenAI image editing")

    if mask is None or not np.any(mask):
        log("No watermark regions detected; skipping OpenAI image edit", verbose)
        return image

    model = model or os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1")

    # Improved prompt: more specific constraints
    default_prompt = (
        "CRITICAL: This is an inpainting task. Fill ONLY the transparent/masked region. "
        "The masked area contains a watermark that must be removed. "
        "You MUST exactly match the surrounding pixels: same colors, same lighting, "
        "same texture, same noise level. The result should look like the watermark "
        "was never there. Do NOT change anything outside the masked area. "
        "Do NOT introduce new objects, patterns, or color shifts. "
        "The filled region must blend seamlessly with its surroundings."
    )
    prompt = prompt or os.getenv("OPENAI_IMAGE_PROMPT", default_prompt)

    # Configuration
    dilation = int(os.getenv("OPENAI_IMAGE_DILATE", "6"))  # Slightly more dilation
    use_crop = os.getenv("OPENAI_IMAGE_CROP", "true").lower() in {"1", "true", "yes"}
    use_color_match = os.getenv("OPENAI_COLOR_MATCH", "true").lower() in {"1", "true", "yes"}
    use_seamless = os.getenv("OPENAI_SEAMLESS_BLEND", "true").lower() in {"1", "true", "yes"}
    divergence_threshold = float(os.getenv("OPENAI_DIVERGENCE_THRESHOLD", "0.4"))
    fallback_on_diverge = os.getenv("OPENAI_FALLBACK_ON_DIVERGE", "true").lower() in {"1", "true", "yes"}

    mask_base = mask.copy()
    mask_edit = _expand_mask(mask_base, dilation)

    # Compute context size based on mask dimensions
    coords = cv2.findNonZero(mask_base)
    if coords is not None:
        _, _, w, h = cv2.boundingRect(coords)
        # Use generous context: at least 150px or 1.5x the mask size
        auto_context = max(150, int(max(w, h) * 1.5))
    else:
        auto_context = 150

    context = int(os.getenv("OPENAI_IMAGE_CONTEXT", str(auto_context)))

    # Crop to region with context
    if use_crop:
        work_image, work_mask, crop_box = _crop_for_mask(image, mask_edit, context, min_context=150)
        blend_mask = mask_base[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]]
        log(f"Cropped to region: {crop_box}, size: {work_image.shape[1]}x{work_image.shape[0]}", verbose)
    else:
        work_image, work_mask = image, mask_edit
        crop_box = None
        blend_mask = mask_base

    # Handle resizing for OpenAI API constraints
    size_override = os.getenv("OPENAI_IMAGE_SIZE")
    target_size = _parse_image_size(size_override)
    fallback_max_edge = int(os.getenv("OPENAI_IMAGE_MAX_EDGE", "1536")) or None

    size_param = None
    if target_size:
        resized_image, resized_mask, back_size = _resize_for_openai(
            work_image, work_mask, target_size=target_size, max_edge=None, verbose=verbose
        )
        if back_size:
            size_param = size_override
    else:
        resized_image, resized_mask, back_size = work_image, work_mask, None

    # Make the API request
    try:
        result = _openai_edit_request(
            resized_image, resized_mask, model, prompt, size_param, verbose=verbose
        )
    except RuntimeError as e:
        message_raw = str(e)
        message = message_raw.lower()

        # Try to recover from size errors
        if back_size is None:
            size_hits = re.findall(r"(\d{3,4}x\d{3,4})", message_raw)
            if size_hits:
                inferred_size = _parse_image_size(size_hits[0])
                if inferred_size:
                    log(f"Retrying with inferred size: {size_hits[0]}", verbose)
                    resized_image, resized_mask, back_size = _resize_for_openai(
                        work_image, work_mask, target_size=inferred_size, max_edge=None, verbose=verbose
                    )
                    result = _openai_edit_request(
                        resized_image, resized_mask, model, prompt, size_hits[0], verbose=verbose
                    )
                else:
                    raise
            elif fallback_max_edge and ("size" in message or "image" in message):
                log(f"Retrying with max edge: {fallback_max_edge}", verbose)
                resized_image, resized_mask, back_size = _resize_for_openai(
                    work_image, work_mask, target_size=None, max_edge=fallback_max_edge, verbose=verbose
                )
                result = _openai_edit_request(
                    resized_image, resized_mask, model, prompt, None, verbose=verbose
                )
            else:
                raise
        else:
            raise

    # Resize back if needed
    if back_size:
        back_w, back_h = back_size
        result = cv2.resize(result, (back_w, back_h), interpolation=cv2.INTER_LINEAR)

    # Ensure result matches work_image dimensions (OpenAI may return different size)
    work_h, work_w = work_image.shape[:2]
    if result.shape[:2] != (work_h, work_w):
        log(f"Resizing GPT result from {result.shape[1]}x{result.shape[0]} to {work_w}x{work_h}", verbose)
        result = cv2.resize(result, (work_w, work_h), interpolation=cv2.INTER_LINEAR)

    # Ensure blend_mask matches work_image dimensions
    if blend_mask.shape[:2] != (work_h, work_w):
        log(f"Resizing blend_mask from {blend_mask.shape[1]}x{blend_mask.shape[0]} to {work_w}x{work_h}", verbose)
        blend_mask = cv2.resize(blend_mask, (work_w, work_h), interpolation=cv2.INTER_NEAREST)

    # === POST-PROCESSING PIPELINE ===

    # Step 1: Check color divergence
    divergence = _compute_color_divergence(work_image, result, blend_mask, verbose=verbose)

    if divergence > divergence_threshold:
        log(f"High color divergence detected ({divergence:.3f} > {divergence_threshold})", verbose)

        if fallback_on_diverge:
            log("Falling back to local inpainting due to divergence", verbose)
            # Use local inpainting instead
            if crop_box:
                local_result = inpaint_image(work_image, blend_mask, use_lama=True, verbose=verbose)
                output = image.copy()
                x1, y1, x2, y2 = crop_box
                output[y1:y2, x1:x2] = local_result
                return output
            else:
                return inpaint_image(image, mask_base, use_lama=True, verbose=verbose)

    # Step 2: Apply color matching to align GPT output with original context
    if use_color_match:
        log("Applying color histogram matching", verbose)
        result = _color_match_region(result, work_image, blend_mask, verbose=verbose)

    # Step 3: Apply seamless (Poisson) blending
    if use_seamless:
        log("Applying seamless Poisson blending", verbose)
        blended = _seamless_clone_region(work_image, result, blend_mask, verbose=verbose)
    else:
        # Fallback to alpha blending
        feather = int(os.getenv("OPENAI_IMAGE_FEATHER", "5"))
        blended = _blend_with_mask(work_image, result, blend_mask, feather=feather)

    # Place back into original image if cropped
    if crop_box:
        output = image.copy()
        x1, y1, x2, y2 = crop_box
        output[y1:y2, x1:x2] = blended
        return output

    return blended


def _boxes_to_mask(boxes, image_shape, pad_ratio=0.08):
    if not boxes:
        return None

    height, width = image_shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)

    for box in boxes:
        x = box["x"]
        y = box["y"]
        w = box["width"]
        h = box["height"]
        pad = max(2, int(max(w, h) * pad_ratio))

        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(width, x + w + pad)
        y2 = min(height, y + h + pad)

        mask[y1:y2, x1:x2] = 255

    return mask


def detect_corner_overlays(image, corner_size=200, verbose=False):
    h, w = image.shape[:2]
    corner_size = min(corner_size, h, w)
    mask = np.zeros((h, w), dtype=np.uint8)

    corners = [
        (0, 0, corner_size, corner_size, "tl"),
        (w - corner_size, 0, w, corner_size, "tr"),
        (0, h - corner_size, corner_size, h, "bl"),
        (w - corner_size, h - corner_size, w, h, "br"),
    ]

    for x1, y1, x2, y2, corner in corners:
        region = image[y1:y2, x1:x2]
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        if val.mean() > 60:
            continue

        seed = ((sat < 35) & (val > 50) & (val < 200)).astype(np.uint8) * 255
        edge = int(corner_size * 0.5)

        if corner == "tl":
            seed[edge:, :] = 0
            seed[:, edge:] = 0
            corner_pt = np.array([0, 0])
        elif corner == "tr":
            seed[edge:, :] = 0
            seed[:, :corner_size - edge] = 0
            corner_pt = np.array([corner_size - 1, 0])
        elif corner == "bl":
            seed[:corner_size - edge, :] = 0
            seed[:, edge:] = 0
            corner_pt = np.array([0, corner_size - 1])
        else:
            seed[:corner_size - edge, :] = 0
            seed[:, :corner_size - edge] = 0
            corner_pt = np.array([corner_size - 1, corner_size - 1])

        ys, xs = np.nonzero(seed)
        if len(ys) == 0:
            continue

        coords = np.stack([xs, ys], axis=1)
        dists = np.linalg.norm(coords - corner_pt, axis=1)
        keep = dists <= (corner_size * 0.6)
        if not np.any(keep):
            continue

        xs = xs[keep]
        ys = ys[keep]

        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        pad = max(6, int(corner_size * 0.12))

        bx1 = max(0, x_min - pad)
        by1 = max(0, y_min - pad)
        bx2 = min(corner_size, x_max + pad)
        by2 = min(corner_size, y_max + pad)

        mask[y1 + by1:y1 + by2, x1 + bx1:x1 + bx2] = 255

    return mask


def _refine_text_mask(text_mask, edge_ratio=0.22, small_coverage=0.03, max_coverage=0.18):
    """
    Keep small text masks, otherwise focus on edge bands to avoid over-removal.
    """
    if text_mask is None or not np.any(text_mask):
        return text_mask

    h, w = text_mask.shape
    total_pixels = h * w
    coverage = np.count_nonzero(text_mask) / max(total_pixels, 1)

    if coverage <= small_coverage:
        return text_mask

    band_h = max(1, int(h * edge_ratio))
    band_w = max(1, int(w * edge_ratio))
    edge_mask = np.zeros_like(text_mask)
    edge_mask[:band_h, :] = 255
    edge_mask[h - band_h:, :] = 255
    edge_mask[:, :band_w] = 255
    edge_mask[:, w - band_w:] = 255

    filtered = cv2.bitwise_and(text_mask, edge_mask)
    filtered_coverage = np.count_nonzero(filtered) / max(total_pixels, 1)

    if filtered_coverage > max_coverage:
        return np.zeros_like(text_mask)

    return filtered


def detect_auto(image, corner_size=100, verbose=False, ai_detect=False, ai_model=None):
    """
    Automatically detect watermarks using multiple strategies.
    """
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    # Check corners
    corner_mask = detect_corners(image, corner_size)
    mask = cv2.bitwise_or(mask, corner_mask)

    # Check for semi-transparent overlays in corners
    for corner_name, (x1, y1, x2, y2) in [
        ("bottom-right", (w - corner_size * 2, h - corner_size, w, h)),
        ("bottom-left", (0, h - corner_size, corner_size * 2, h)),
        ("top-right", (w - corner_size * 2, 0, w, corner_size)),
        ("top-left", (0, 0, corner_size * 2, corner_size)),
    ]:
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        region = image[y1:y2, x1:x2]

        # Detect high-contrast small regions (typical of watermarks)
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        std = np.std(gray)

        if std > 30:  # Has significant contrast
            region_mask = detect_watermark_region(region)
            if region_mask is not None:
                mask[y1:y2, x1:x2] = cv2.bitwise_or(mask[y1:y2, x1:x2], region_mask)

    # Add text detection, focusing on edge bands for common watermark placement
    text_mask = detect_text(image, verbose=verbose)
    text_mask = _refine_text_mask(text_mask)

    if text_mask is not None and np.any(text_mask):
        kernel = np.ones((7, 7), np.uint8)
        text_mask = cv2.dilate(text_mask, kernel, iterations=1)
        mask = cv2.bitwise_or(mask, text_mask)

    # AI-assisted detection for hard cases
    if ai_detect:
        ai_boxes = detect_ai(image, model=ai_model, verbose=verbose)
        ai_mask = _boxes_to_mask(ai_boxes, image.shape)
        if ai_mask is not None and np.any(ai_mask):
            mask = cv2.bitwise_or(mask, ai_mask)

    # If mask is tiny, run a permissive corner overlay pass
    mask_pixels = np.count_nonzero(mask)
    total_pixels = h * w
    mask_percent = (mask_pixels / total_pixels) * 100

    if mask_percent < 0.05:
        log("Auto mask small; running permissive corner overlay detection", verbose)
        overlay_size = min(200, max(corner_size, 160))
        overlay_mask = detect_corner_overlays(image, corner_size=overlay_size, verbose=verbose)
        if overlay_mask is not None and np.any(overlay_mask):
            mask = cv2.bitwise_or(mask, overlay_mask)

    return mask


def create_region_mask(image, region_str):
    """
    Create a mask from a region specification (x,y,width,height).
    """
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    try:
        parts = [int(x.strip()) for x in region_str.split(",")]
        if len(parts) == 4:
            x, y, rw, rh = parts
            mask[y:y+rh, x:x+rw] = 255
    except (ValueError, IndexError):
        pass

    return mask


def _lama_inpaint(image, mask, device):
    lama = SimpleLama(device=device)
    # LaMa expects RGB, OpenCV uses BGR
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result_rgb = lama(image_rgb, mask)
    result = cv2.cvtColor(np.array(result_rgb), cv2.COLOR_RGB2BGR)
    return result


def inpaint_image(image, mask, use_lama=True, verbose=False):
    """
    Inpaint the masked regions of the image.
    Uses LaMa if available, otherwise falls back to OpenCV.
    """
    if not np.any(mask):
        log("No watermark regions detected", verbose)
        return image

    if use_lama and LAMA_AVAILABLE:
        log("Using LaMa inpainting", verbose)
        try:
            import torch
            if torch.backends.mps.is_available():
                device = torch.device("mps")
                log("Using MPS (Apple Silicon)", verbose)
            else:
                device = torch.device("cpu")
                log("Using CPU", verbose)

            return _lama_inpaint(image, mask, device)
        except Exception as e:
            log(f"LaMa failed on preferred device, retrying on CPU: {e}", verbose)
            try:
                import torch
                return _lama_inpaint(image, mask, torch.device("cpu"))
            except Exception as e2:
                log(f"LaMa failed, falling back to OpenCV: {e2}", verbose)

    log("Using OpenCV inpainting (TELEA + NS blend)", verbose)
    # OpenCV inpainting - use both algorithms and blend for best results
    # TELEA: Fast marching method - better for larger regions
    result_telea = cv2.inpaint(image, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    # NS: Navier-Stokes - better for texture preservation
    result_ns = cv2.inpaint(image, mask, inpaintRadius=5, flags=cv2.INPAINT_NS)
    # Blend 50/50 for balanced result
    result = cv2.addWeighted(result_telea, 0.5, result_ns, 0.5, 0)
    return result


def main():
    parser = argparse.ArgumentParser(description="Remove watermarks from images")
    parser.add_argument("--input", "-i", required=True, help="Input image path")
    parser.add_argument("--output", "-o", required=True, help="Output image path")
    parser.add_argument("--mode", "-m", default="auto",
                        choices=["auto", "corners", "text", "region"],
                        help="Detection mode")
    parser.add_argument("--engine", default="inpaint",
                        choices=["inpaint", "gpt-image"],
                        help="Cleanup engine: inpaint (local) or gpt-image (OpenAI)")
    parser.add_argument("--region", "-r", help="Region to remove: x,y,width,height")
    parser.add_argument("--corner-size", type=int, default=100,
                        help="Size of corner regions to check")
    parser.add_argument("--no-lama", action="store_true",
                        help="Don't use LaMa, use OpenCV inpainting instead")
    parser.add_argument("--ai-detect", action="store_true",
                        help="Use OpenAI to detect watermarks (requires OPENAI_API_KEY)")
    parser.add_argument("--ai-model", help="OpenAI model override (default from OPENAI_MODEL)")
    parser.add_argument("--image-model", help="OpenAI image model override (default from OPENAI_IMAGE_MODEL)")
    parser.add_argument("--image-prompt", help="OpenAI image edit prompt override")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable verbose output")
    parser.add_argument("--save-mask", help="Save the detection mask to this path")

    args = parser.parse_args()

    # Load image
    log(f"Loading image: {args.input}", args.verbose)
    image = cv2.imread(args.input)

    if image is None:
        print(f"Error: Could not load image: {args.input}", file=sys.stderr)
        sys.exit(1)

    log(f"Image size: {image.shape[1]}x{image.shape[0]}", args.verbose)

    # Generate mask based on mode
    log(f"Detection mode: {args.mode}", args.verbose)

    if args.mode == "auto":
        mask = detect_auto(
            image,
            args.corner_size,
            verbose=args.verbose,
            ai_detect=args.ai_detect,
            ai_model=args.ai_model
        )
    elif args.mode == "corners":
        mask = detect_corners(image, args.corner_size)
    elif args.mode == "text":
        mask = detect_text(image, verbose=args.verbose)
    elif args.mode == "region":
        if not args.region:
            print("Error: --region required when using region mode", file=sys.stderr)
            sys.exit(1)
        mask = create_region_mask(image, args.region)
    else:
        mask = detect_auto(
            image,
            args.corner_size,
            verbose=args.verbose,
            ai_detect=args.ai_detect,
            ai_model=args.ai_model
        )

    # Save mask if requested
    if args.save_mask:
        cv2.imwrite(args.save_mask, mask)
        log(f"Saved mask to: {args.save_mask}", args.verbose)

    # Check if any watermarks were detected
    mask_pixels = np.count_nonzero(mask)
    total_pixels = mask.shape[0] * mask.shape[1]
    mask_percent = (mask_pixels / total_pixels) * 100

    log(f"Mask coverage: {mask_percent:.2f}% ({mask_pixels} pixels)", args.verbose)

    if mask_pixels == 0:
        log("No watermarks detected, copying original image", args.verbose)
        result = image
    else:
        if args.engine == "gpt-image":
            result = openai_image_edit(
                image,
                mask,
                model=args.image_model,
                prompt=args.image_prompt,
                verbose=args.verbose
            )
        else:
            # Inpaint
            result = inpaint_image(image, mask, use_lama=not args.no_lama, verbose=args.verbose)

    # Save result
    cv2.imwrite(args.output, result)
    log(f"Saved result to: {args.output}", args.verbose)

    print(json.dumps({
        "success": True,
        "input": args.input,
        "output": args.output,
        "mask_coverage": mask_percent,
        "mode": args.mode,
        "engine": args.engine,
        "lama_used": LAMA_AVAILABLE and not args.no_lama if args.engine == "inpaint" else False
    }))


if __name__ == "__main__":
    main()
