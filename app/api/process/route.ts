import { NextRequest, NextResponse } from "next/server";

// Backend API URL - defaults to localhost:8001 for docker-compose
const BACKEND_URL = process.env.BACKEND_URL || "http://localhost:8001";

// Max file size (16MB)
const MAX_FILE_SIZE = 16 * 1024 * 1024;

// Allowed file extensions
const ALLOWED_EXTENSIONS = new Set([".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"]);

// Get file extension
function getExtension(filename: string): string {
  const ext = filename.slice(filename.lastIndexOf(".")).toLowerCase();
  return ext || ".png";
}

export async function POST(request: NextRequest) {
  try {
    const formData = await request.formData();
    const file = formData.get("image") as File | null;
    const mode = (formData.get("mode") as string) || "auto";
    const region = formData.get("region") as string | null;
    const engine = (formData.get("engine") as string) || "inpaint";

    if (!file) {
      return NextResponse.json(
        { success: false, error: "No image uploaded" },
        { status: 400 }
      );
    }

    if (file.size > MAX_FILE_SIZE) {
      return NextResponse.json(
        { success: false, error: "File too large (max 16MB)" },
        { status: 400 }
      );
    }

    const ext = getExtension(file.name);
    if (!ALLOWED_EXTENSIONS.has(ext)) {
      return NextResponse.json(
        { success: false, error: "Unsupported file type" },
        { status: 400 }
      );
    }

    // Forward request to FastAPI backend
    const backendFormData = new FormData();
    backendFormData.append("image", file);
    backendFormData.append("mode", mode);
    if (region) {
      backendFormData.append("region", region);
    }
    backendFormData.append("engine", engine);

    console.log(`Forwarding to backend: ${BACKEND_URL}/process`);

    const response = await fetch(`${BACKEND_URL}/process`, {
      method: "POST",
      body: backendFormData,
    });

    const data = await response.json();

    if (!response.ok) {
      // Handle rate limit errors specially
      if (response.status === 429) {
        return NextResponse.json(
          {
            success: false,
            error: data.detail || "Rate limit exceeded",
            rateLimited: true,
          },
          { status: 429 }
        );
      }
      return NextResponse.json(
        { success: false, error: data.detail || "Backend processing failed" },
        { status: response.status }
      );
    }

    // Rewrite URLs to proxy through Next.js
    // The backend returns URLs like /uploads/xxx.png
    // We need to proxy these through our API at /api/uploads/xxx.png
    const responseData: Record<string, unknown> = {
      success: true,
      original: `/api${data.original}`,
      cleaned: `/api${data.cleaned}`,
      mode: data.mode,
      engine: data.engine,
    };

    // Pass through rate limit info if present
    if (data.gpt_remaining !== undefined) {
      responseData.gpt_remaining = data.gpt_remaining;
      responseData.gpt_reset_hours = data.gpt_reset_hours;
    }

    return NextResponse.json(responseData);
  } catch (error) {
    console.error("Process error:", error);

    // Check if it's a connection error
    if (error instanceof TypeError && error.message.includes("fetch")) {
      return NextResponse.json(
        {
          success: false,
          error: "Backend service unavailable. Make sure the Python backend is running on " + BACKEND_URL,
        },
        { status: 503 }
      );
    }

    return NextResponse.json(
      { success: false, error: (error as Error).message },
      { status: 500 }
    );
  }
}
