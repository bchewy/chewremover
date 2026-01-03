"use client";

import { useState, useRef, useEffect, useCallback } from "react";

// Types
interface Selection {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface Toast {
  id: string;
  message: string;
  type: "info" | "success" | "error";
  hiding?: boolean;
}

interface LoadingMessage {
  status: string;
  sub: string;
}

// Loading messages
const loadingMessages: LoadingMessage[] = [
  { status: "Analyzing image...", sub: "Examining pixels and patterns" },
  { status: "Detecting watermark...", sub: "Locating the marked region" },
  { status: "Preparing canvas...", sub: "Setting up the workspace" },
  { status: "Invoking the AI...", sub: "Neural networks activating" },
  { status: "Reconstructing pixels...", sub: "Filling in the gaps" },
  { status: "Matching colors...", sub: "Blending seamlessly" },
  { status: "Refining edges...", sub: "Smoothing the transitions" },
  { status: "Almost there...", sub: "Final touches in progress" },
  { status: "Polishing result...", sub: "Making it perfect" },
];

const loadingSteps = ["Analyzing", "Processing", "Inpainting", "Blending", "Finalizing"];

// Icons
const UploadIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4M17 8l-5-5-5 5M12 3v12" />
  </svg>
);

const PlusIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d="M12 5v14M5 12h14" />
  </svg>
);

const DownloadIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4M7 10l5 5 5-5M12 15V3" />
  </svg>
);

const CheckIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d="M20 6L9 17l-5-5" />
  </svg>
);

const ResetIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d="M3 12a9 9 0 109-9 9.75 9.75 0 00-6.74 2.74L3 8" />
    <path d="M3 3v5h5" />
  </svg>
);

const InfoIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <circle cx="12" cy="12" r="10" />
    <path d="M12 16v-4M12 8h.01" />
  </svg>
);

const CompareIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round">
    <path d="M18 8l4 4-4 4M6 8l-4 4 4 4" />
  </svg>
);

const SparkleIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
    <path d="M12 3v3m0 12v3M3 12h3m12 0h3M5.6 5.6l2.15 2.15m8.5 8.5l2.15 2.15M5.6 18.4l2.15-2.15m8.5-8.5l2.15-2.15" />
  </svg>
);

export default function Home() {
  // State
  const [currentFile, setCurrentFile] = useState<File | null>(null);
  const [currentImage, setCurrentImage] = useState<HTMLImageElement | null>(null);
  const [showUpload, setShowUpload] = useState(true);
  const [showRegionModal, setShowRegionModal] = useState(false);
  const [showResult, setShowResult] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [isDragover, setIsDragover] = useState(false);
  const [selection, setSelection] = useState<Selection | null>(null);
  const [currentEngine, setCurrentEngine] = useState<"inpaint" | "gpt-image">("inpaint");
  const [toasts, setToasts] = useState<Toast[]>([]);
  const [originalUrl, setOriginalUrl] = useState<string>("");
  const [cleanedUrl, setCleanedUrl] = useState<string>("");
  const [comparePos, setComparePos] = useState(50);
  const [zoomLevel, setZoomLevel] = useState(1);
  const [panX, setPanX] = useState(0);
  const [panY, setPanY] = useState(0);
  const [loadingMessage, setLoadingMessage] = useState(loadingMessages[0]);
  const [loadingStep, setLoadingStep] = useState(loadingSteps[0]);

  // Refs
  const fileInputRef = useRef<HTMLInputElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const canvasContainerRef = useRef<HTMLDivElement>(null);
  const canvasWrapperRef = useRef<HTMLDivElement>(null);
  const compareRef = useRef<HTMLDivElement>(null);
  const isSelectingRef = useRef(false);
  const startXRef = useRef(0);
  const startYRef = useRef(0);
  const isDraggingCompareRef = useRef(false);
  const loadingIntervalRef = useRef<NodeJS.Timeout | null>(null);

  // Toast system
  const showToast = useCallback((message: string, type: Toast["type"] = "info") => {
    const id = Math.random().toString(36).slice(2);
    setToasts((prev) => [...prev, { id, message, type }]);

    setTimeout(() => {
      setToasts((prev) =>
        prev.map((t) => (t.id === id ? { ...t, hiding: true } : t))
      );
      setTimeout(() => {
        setToasts((prev) => prev.filter((t) => t.id !== id));
      }, 200);
    }, 3000);
  }, []);

  // Loading animation
  const startLoadingAnimation = useCallback(() => {
    let messageIndex = 0;
    let stepIndex = 0;

    const updateMessage = () => {
      setLoadingMessage(loadingMessages[messageIndex]);
      setLoadingStep(loadingSteps[stepIndex]);
      messageIndex = (messageIndex + 1) % loadingMessages.length;
      stepIndex = Math.min(stepIndex + 1, loadingSteps.length - 1);
    };

    updateMessage();
    loadingIntervalRef.current = setInterval(updateMessage, 2200);
  }, []);

  const stopLoadingAnimation = useCallback(() => {
    if (loadingIntervalRef.current) {
      clearInterval(loadingIntervalRef.current);
      loadingIntervalRef.current = null;
    }
  }, []);

  // File handling
  const handleFile = useCallback(
    async (file: File) => {
      if (!file?.type.startsWith("image/")) {
        showToast("Please upload an image file", "error");
        return;
      }

      if (file.size > 16 * 1024 * 1024) {
        showToast("Image must be under 16MB", "error");
        return;
      }

      // Reset file input so same file can be selected again
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }

      try {
        const img = await loadImage(file);
        setCurrentFile(file);
        setCurrentImage(img);
        setShowUpload(false);
        setShowRegionModal(true);
      } catch (err) {
        console.error("Failed to load image:", err);
        const message = err instanceof Error ? err.message : "Failed to load image";
        showToast(message, "error");
      }
    },
    [showToast]
  );

  const loadImage = (file: File): Promise<HTMLImageElement> => {
    return new Promise((resolve, reject) => {
      // Set a timeout for slow loading
      const timeout = setTimeout(() => {
        reject(new Error("Image loading timed out"));
      }, 30000);

      const reader = new FileReader();

      reader.onload = () => {
        const img = new Image();

        img.onload = () => {
          clearTimeout(timeout);
          // Verify image has valid dimensions
          if (img.naturalWidth === 0 || img.naturalHeight === 0) {
            reject(new Error("Image has invalid dimensions"));
            return;
          }
          resolve(img);
        };

        img.onerror = () => {
          clearTimeout(timeout);
          reject(new Error("Failed to decode image"));
        };

        img.src = reader.result as string;
      };

      reader.onerror = () => {
        clearTimeout(timeout);
        reject(new Error("Failed to read file"));
      };

      reader.readAsDataURL(file);
    });
  };

  // Process region
  const processRegion = async (region: Selection) => {
    if (!currentFile) return;

    setShowRegionModal(false);
    setIsLoading(true);
    startLoadingAnimation();

    const formData = new FormData();
    formData.append("image", currentFile);
    formData.append("mode", "region");
    formData.append("region", `${region.x},${region.y},${region.w},${region.h}`);
    formData.append("engine", currentEngine);

    try {
      const res = await fetch("/api/process", { method: "POST", body: formData });
      const data = await res.json();

      if (data.success) {
        setOriginalUrl(data.original);
        setCleanedUrl(data.cleaned);
        setShowResult(true);
        setComparePos(50);

        // Show remaining GPT requests if applicable
        if (data.gpt_remaining !== undefined) {
          showToast(`Watermark removed! ${data.gpt_remaining} GPT requests remaining`, "success");
        } else {
          showToast("Watermark removed successfully!", "success");
        }
      } else if (data.rateLimited) {
        // Rate limit exceeded
        showToast(data.error, "error");
        setCurrentEngine("inpaint"); // Switch to inpaint
        setShowRegionModal(true);
        setShowUpload(false);
      } else {
        showToast("Error: " + data.error, "error");
        if (!cleanedUrl) setShowUpload(true);
      }
    } catch (err) {
      showToast("Connection error: " + (err as Error).message, "error");
      if (!cleanedUrl) setShowUpload(true);
    }

    stopLoadingAnimation();
    setIsLoading(false);
  };

  // Draw canvas
  const drawCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx || !currentImage) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(currentImage, 0, 0);

    if (selection && selection.w > 0 && selection.h > 0) {
      // Draw dimmed overlay
      ctx.fillStyle = "rgba(0, 0, 0, 0.5)";
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      // Clear the selection area
      ctx.clearRect(selection.x, selection.y, selection.w, selection.h);
      ctx.drawImage(
        currentImage,
        selection.x,
        selection.y,
        selection.w,
        selection.h,
        selection.x,
        selection.y,
        selection.w,
        selection.h
      );

      // Draw selection border
      const lineWidth = Math.max(2, canvas.width / 500);
      ctx.strokeStyle = "#e8c47c";
      ctx.lineWidth = lineWidth;
      ctx.setLineDash([]);
      ctx.strokeRect(selection.x, selection.y, selection.w, selection.h);

      // Draw corner handles
      const handleSize = Math.max(8, canvas.width / 100);
      ctx.fillStyle = "#e8c47c";

      ctx.fillRect(selection.x - handleSize / 2, selection.y - handleSize / 2, handleSize, handleSize);
      ctx.fillRect(selection.x + selection.w - handleSize / 2, selection.y - handleSize / 2, handleSize, handleSize);
      ctx.fillRect(selection.x - handleSize / 2, selection.y + selection.h - handleSize / 2, handleSize, handleSize);
      ctx.fillRect(selection.x + selection.w - handleSize / 2, selection.y + selection.h - handleSize / 2, handleSize, handleSize);
    }
  }, [currentImage, selection]);

  // Initialize canvas when modal opens
  useEffect(() => {
    if (!showRegionModal || !currentImage) return;

    // Use requestAnimationFrame to ensure DOM is rendered and refs are populated
    const initCanvas = () => {
      const canvas = canvasRef.current;
      const container = canvasContainerRef.current;

      if (!canvas || !container) {
        // Refs not ready yet, try again next frame
        requestAnimationFrame(initCanvas);
        return;
      }

      const containerRect = container.getBoundingClientRect();

      // If container has no dimensions yet (CSS not applied), retry
      if (containerRect.width === 0 || containerRect.height === 0) {
        requestAnimationFrame(initCanvas);
        return;
      }

      const maxW = containerRect.width - 32;
      const maxH = containerRect.height - 32;
      const imgRatio = currentImage.naturalWidth / currentImage.naturalHeight;
      const containerRatio = maxW / maxH;

      let displayW: number, displayH: number;
      if (imgRatio > containerRatio) {
        displayW = Math.min(maxW, currentImage.naturalWidth);
        displayH = displayW / imgRatio;
      } else {
        displayH = Math.min(maxH, currentImage.naturalHeight);
        displayW = displayH * imgRatio;
      }

      canvas.width = currentImage.naturalWidth;
      canvas.height = currentImage.naturalHeight;
      canvas.style.width = displayW + "px";
      canvas.style.height = displayH + "px";

      setZoomLevel(1);
      setPanX(0);
      setPanY(0);
      setSelection(null);

      // Draw initial canvas state
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(currentImage, 0, 0);
      }
    };

    requestAnimationFrame(initCanvas);
  }, [showRegionModal, currentImage]);

  // Redraw canvas when selection changes
  useEffect(() => {
    drawCanvas();
  }, [selection, drawCanvas]);

  // Canvas pointer events
  const getCanvasPoint = (e: React.PointerEvent | PointerEvent): { x: number; y: number } => {
    const canvas = canvasRef.current;
    if (!canvas) return { x: 0, y: 0 };

    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;

    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  };

  const handleCanvasPointerDown = (e: React.PointerEvent) => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    e.preventDefault();
    e.stopPropagation();

    // Try to capture pointer, but don't fail if it doesn't work
    try {
      canvas.setPointerCapture(e.pointerId);
    } catch {
      // Pointer capture not available, will use window events
    }

    isSelectingRef.current = true;
    const p = getCanvasPoint(e);
    startXRef.current = p.x;
    startYRef.current = p.y;
    setSelection({ x: p.x, y: p.y, w: 0, h: 0 });
  };

  const handleCanvasPointerMove = (e: React.PointerEvent) => {
    if (!isSelectingRef.current) return;
    e.preventDefault();
    const p = getCanvasPoint(e);
    setSelection({
      x: Math.min(startXRef.current, p.x),
      y: Math.min(startYRef.current, p.y),
      w: Math.abs(p.x - startXRef.current),
      h: Math.abs(p.y - startYRef.current),
    });
  };

  const handleCanvasPointerUp = useCallback(() => {
    if (!isSelectingRef.current) return;
    isSelectingRef.current = false;

    // Keep the current selection for the button state
    setSelection((currentSelection) => {
      if (currentSelection && currentSelection.w > 10 && currentSelection.h > 10) {
        const canvas = canvasRef.current;
        if (canvas) {
          return {
            x: Math.max(0, Math.round(currentSelection.x)),
            y: Math.max(0, Math.round(currentSelection.y)),
            w: Math.min(canvas.width - currentSelection.x, Math.round(currentSelection.w)),
            h: Math.min(canvas.height - currentSelection.y, Math.round(currentSelection.h)),
          };
        }
      }
      return null;
    });
  }, []);

  // Window-level pointer up listener for handling release outside canvas
  useEffect(() => {
    const handleWindowPointerUp = () => {
      if (isSelectingRef.current) {
        handleCanvasPointerUp();
      }
    };
    window.addEventListener('pointerup', handleWindowPointerUp);
    return () => window.removeEventListener('pointerup', handleWindowPointerUp);
  }, [handleCanvasPointerUp]);

  // Compare slider
  const handleComparePointerDown = (e: React.PointerEvent) => {
    isDraggingCompareRef.current = true;
    (e.target as HTMLElement).setPointerCapture(e.pointerId);
    e.preventDefault();
  };

  const handleComparePointerMove = (e: React.PointerEvent) => {
    if (!isDraggingCompareRef.current || !compareRef.current) return;
    e.preventDefault();
    const rect = compareRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    setComparePos(Math.max(0, Math.min(100, (x / rect.width) * 100)));
  };

  const handleComparePointerUp = () => {
    isDraggingCompareRef.current = false;
  };

  // Reset
  const handleReset = () => {
    setSelection(null);
    setZoomLevel(1);
    setPanX(0);
    setPanY(0);
  };

  // New image
  const handleNewImage = () => {
    setShowResult(false);
    setShowRegionModal(false);
    setShowUpload(true);
    setCurrentFile(null);
    setCurrentImage(null);
    setOriginalUrl("");
    setCleanedUrl("");
    setSelection(null);
  };

  // Drag and drop
  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragover(true);
  };

  const handleDragLeave = () => {
    setIsDragover(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragover(false);
    if (e.dataTransfer.files.length) {
      handleFile(e.dataTransfer.files[0]);
    }
  };

  // Keyboard shortcuts
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && showRegionModal) {
        setShowRegionModal(false);
        if (!cleanedUrl) setShowUpload(true);
      }
    };

    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [showRegionModal, cleanedUrl]);

  return (
    <>
      {/* Toast Container */}
      <div className="toast-container">
        {toasts.map((toast) => (
          <div key={toast.id} className={`toast ${toast.type} ${toast.hiding ? "hiding" : ""}`}>
            {toast.message}
          </div>
        ))}
      </div>

      {/* Upload State */}
      <div className={`upload-state ${!showUpload ? "hidden" : ""}`}>
        <div className="upload-header">
          <h1>Chewremover</h1>
          <p className="tagline">Chew through AI watermarks with neural inpainting</p>
          <p className="subtitle">Remove Gemini sparkles, DALL-E signatures, and other AI generator marks from your images</p>
        </div>

        <div className="how-it-works">
          <div className="step">
            <div className="step-number">1</div>
            <div className="step-content">
              <span className="step-title">Upload</span>
              <span className="step-desc">Drop your image</span>
            </div>
          </div>
          <div className="step-arrow">→</div>
          <div className="step">
            <div className="step-number">2</div>
            <div className="step-content">
              <span className="step-title">Select</span>
              <span className="step-desc">Mark the watermark</span>
            </div>
          </div>
          <div className="step-arrow">→</div>
          <div className="step">
            <div className="step-number">3</div>
            <div className="step-content">
              <span className="step-title">Remove</span>
              <span className="step-desc">AI fills the gap</span>
            </div>
          </div>
        </div>

        <label
          className={`upload-zone ${isDragover ? "dragover" : ""}`}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            onChange={(e) => e.target.files?.[0] && handleFile(e.target.files[0])}
            style={{ display: "none" }}
          />
          <div className="upload-icon">
            <UploadIcon />
          </div>
          <div className="upload-text">
            <strong>Drop image or tap to upload</strong>
            <span>PNG, JPG, WebP up to 16MB</span>
          </div>
        </label>

        <div className="tech-badges">
          <span className="tech-badge highlight">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
              <path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5" />
            </svg>
            LaMa Neural Network
          </span>
          <span className="tech-badge">Auto-Detection</span>
          <span className="tech-badge">Local Processing</span>
        </div>
      </div>

      {/* Main Compare Viewer */}
      {showResult && (
        <div className="viewer">
          <div className="compare-labels">
            <span className="compare-label">Before</span>
            <span className="compare-label right">After</span>
          </div>
          <div className="compare-container">
            <div
              ref={compareRef}
              className="compare"
              style={{ "--pos": `${comparePos}%` } as React.CSSProperties}
              onClick={(e) => {
                if (isDraggingCompareRef.current) return;
                const rect = compareRef.current!.getBoundingClientRect();
                setComparePos(((e.clientX - rect.left) / rect.width) * 100);
              }}
            >
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={cleanedUrl} alt="Cleaned image" />
              <div className="compare-clip">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={originalUrl} alt="Original image" />
              </div>
              <div className="compare-divider" />
              <div
                className="compare-handle"
                onPointerDown={handleComparePointerDown}
                onPointerMove={handleComparePointerMove}
                onPointerUp={handleComparePointerUp}
              >
                <CompareIcon />
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Action Bar */}
      <div className={`action-bar ${!showResult ? "hidden" : ""}`}>
        <button className="btn btn-secondary" onClick={handleNewImage}>
          <PlusIcon />
          <span>New Image</span>
        </button>
        <a className="btn btn-primary" href={cleanedUrl} download={`cleaned_${currentFile?.name || "image.png"}`}>
          <DownloadIcon />
          <span>Download</span>
        </a>
      </div>

      {/* Loading Overlay */}
      <div className={`loading-overlay ${!isLoading ? "hidden" : ""}`}>
        <div className="loading-content">
          <div className="loading-visual">
            <div className="loading-orbit" />
            <div className="loading-orbit" />
            <div className="loading-orbit" />
            <div className="loading-center">
              <SparkleIcon />
            </div>
          </div>
          <div className="loading-text">
            <div className="loading-status">
              <span>{loadingMessage.status}</span>
            </div>
            <div className="loading-substatus">{loadingMessage.sub}</div>
          </div>
          <div className="loading-progress-container">
            <div className="loading-progress">
              <div className="loading-progress-bar" />
            </div>
            <div className="loading-step">
              <span className="current">{loadingStep}</span>
            </div>
          </div>
        </div>
      </div>

      {/* Region Selection Modal */}
      <div className={`region-modal ${!showRegionModal ? "hidden" : ""}`}>
        <div className="region-header">
          <h2>Select Watermark Area</h2>
          <div className="region-header-actions">
            <button className="btn-icon" onClick={handleReset} title="Reset selection">
              <ResetIcon />
            </button>
          </div>
        </div>
        <div ref={canvasContainerRef} className="region-canvas-container">
          <div
            ref={canvasWrapperRef}
            className="region-canvas-wrapper"
            style={{ transform: `translate(${panX}px, ${panY}px) scale(${zoomLevel})` }}
          >
            <canvas
              ref={canvasRef}
              style={{ touchAction: "none", cursor: "crosshair" }}
              onPointerDown={handleCanvasPointerDown}
              onPointerMove={handleCanvasPointerMove}
              onPointerUp={handleCanvasPointerUp}
            />
          </div>
          <div className="zoom-controls">
            <button className="zoom-btn" onClick={() => setZoomLevel((z) => Math.min(5, z * 1.25))}>
              +
            </button>
            <div className="zoom-level">{Math.round(zoomLevel * 100)}%</div>
            <button className="zoom-btn" onClick={() => setZoomLevel((z) => Math.max(0.5, z / 1.25))}>
              −
            </button>
          </div>
        </div>
        <div className="region-footer">
          <div className="region-hint">
            <InfoIcon />
            <span>Draw a rectangle around the watermark</span>
          </div>
          <div className="engine-selector" role="radiogroup" aria-label="Choose removal engine">
            <button
              className={`engine-option ${currentEngine === "inpaint" ? "selected" : ""}`}
              onClick={() => setCurrentEngine("inpaint")}
              type="button"
              role="radio"
              aria-checked={currentEngine === "inpaint"}
            >
              <div className="engine-option-radio">
                <div className="engine-option-radio-dot" />
              </div>
              <div className="engine-option-icon">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                  <path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5" />
                </svg>
              </div>
              <div className="engine-option-content">
                <span className="engine-option-name">LaMa Inpaint</span>
                <span className="engine-option-desc">Fast &bull; Local &bull; Unlimited</span>
              </div>
              <span className="engine-badge fast">Fast</span>
            </button>
            <button
              className={`engine-option ${currentEngine === "gpt-image" ? "selected" : ""}`}
              onClick={() => setCurrentEngine("gpt-image")}
              type="button"
              role="radio"
              aria-checked={currentEngine === "gpt-image"}
            >
              <div className="engine-option-radio">
                <div className="engine-option-radio-dot" />
              </div>
              <div className="engine-option-icon">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                  <path d="M21 15a2 2 0 01-2 2H7l-4 4V5a2 2 0 012-2h14a2 2 0 012 2z" />
                  <path d="M8 10h.01M12 10h.01M16 10h.01" />
                </svg>
              </div>
              <div className="engine-option-content">
                <span className="engine-option-name">GPT Image</span>
                <span className="engine-option-desc">Slower &bull; OpenAI API &bull; 5 free/6hrs</span>
              </div>
              <span className="engine-badge limited">5 free</span>
            </button>
          </div>
          <div className="region-footer-actions">
            <button
              className="btn btn-secondary"
              onClick={() => {
                setShowRegionModal(false);
                if (!cleanedUrl) setShowUpload(true);
              }}
            >
              Cancel
            </button>
            <button
              className="btn btn-primary"
              disabled={!selection || selection.w < 10 || selection.h < 10}
              onClick={() => selection && processRegion(selection)}
            >
              <CheckIcon />
              <span>Remove</span>
            </button>
          </div>
        </div>
      </div>
    </>
  );
}
