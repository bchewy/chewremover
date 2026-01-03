import { NextRequest, NextResponse } from "next/server";

// Backend API URL - defaults to localhost:8001 for docker-compose (maps 8001:8000)
const BACKEND_URL = process.env.BACKEND_URL || "http://localhost:8001";

export async function GET(
  request: NextRequest,
  { params }: { params: Promise<{ path: string[] }> }
) {
  try {
    const { path } = await params;
    const filePath = path.join("/");

    // Proxy the request to the backend
    const response = await fetch(`${BACKEND_URL}/uploads/${filePath}`);

    if (!response.ok) {
      return NextResponse.json(
        { error: "File not found" },
        { status: response.status }
      );
    }

    // Get the content type from the backend response
    const contentType = response.headers.get("content-type") || "application/octet-stream";

    // Stream the response body
    const blob = await response.blob();

    return new NextResponse(blob, {
      headers: {
        "Content-Type": contentType,
        "Cache-Control": "public, max-age=31536000, immutable",
      },
    });
  } catch (error) {
    console.error("Proxy error:", error);
    return NextResponse.json(
      { error: "Failed to fetch file from backend" },
      { status: 502 }
    );
  }
}
