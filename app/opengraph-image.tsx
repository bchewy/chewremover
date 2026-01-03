import { ImageResponse } from "next/og";

export const runtime = "edge";

export const alt = "Chewremover - AI Watermark Remover";
export const size = {
  width: 1200,
  height: 630,
};
export const contentType = "image/png";

export default async function Image() {
  return new ImageResponse(
    (
      <div
        style={{
          height: "100%",
          width: "100%",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          backgroundColor: "#1a1814",
          fontFamily: "Georgia, serif",
        }}
      >
        {/* Subtle glow */}
        <div
          style={{
            position: "absolute",
            width: 400,
            height: 300,
            background: "radial-gradient(ellipse, rgba(232,196,124,0.12) 0%, transparent 70%)",
            top: 100,
          }}
        />

        {/* Icon */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            width: 140,
            height: 140,
            backgroundColor: "#1a1814",
            borderRadius: 24,
            border: "2px solid #2a2722",
            marginBottom: 40,
          }}
        >
          <svg
            width="80"
            height="80"
            viewBox="-60 -60 120 120"
            fill="#e8c47c"
          >
            <path d="M0-50C-27.6-50-50-27.6-50 0s22.4 50 50 50c12.5 0 24-4.5 32.5-12.5l-20-20c-3.5 3-8 5-12.5 5-11 0-20-9-20-20s9-20 20-20c4.5 0 9 2 12.5 5l20-20C24-40.5 12.5-50 0-50z" />
            <path d="M20 0l35-25v50z" />
          </svg>
        </div>

        {/* Title */}
        <div
          style={{
            fontSize: 72,
            fontWeight: 400,
            background: "linear-gradient(135deg, #fff8eb 0%, #e8c47c 100%)",
            backgroundClip: "text",
            color: "transparent",
            marginBottom: 20,
          }}
        >
          Chewremover
        </div>

        {/* Tagline */}
        <div
          style={{
            fontSize: 28,
            fontWeight: 300,
            color: "rgba(255, 248, 235, 0.9)",
            fontFamily: "system-ui, sans-serif",
            marginBottom: 50,
          }}
        >
          Chew through AI watermarks with neural inpainting
        </div>

        {/* Tech badges */}
        <div
          style={{
            display: "flex",
            gap: 16,
            fontFamily: "system-ui, sans-serif",
            fontSize: 16,
            fontWeight: 500,
          }}
        >
          <div
            style={{
              padding: "10px 24px",
              borderRadius: 20,
              backgroundColor: "rgba(232, 196, 124, 0.15)",
              border: "1px solid rgba(232, 196, 124, 0.3)",
              color: "#e8c47c",
            }}
          >
            LaMa Neural Net
          </div>
          <div
            style={{
              padding: "10px 24px",
              borderRadius: 20,
              backgroundColor: "rgba(255, 248, 235, 0.08)",
              border: "1px solid rgba(255, 248, 235, 0.15)",
              color: "rgba(255, 248, 235, 0.65)",
            }}
          >
            Fast
          </div>
          <div
            style={{
              padding: "10px 24px",
              borderRadius: 20,
              backgroundColor: "rgba(255, 248, 235, 0.08)",
              border: "1px solid rgba(255, 248, 235, 0.15)",
              color: "rgba(255, 248, 235, 0.65)",
            }}
          >
            Local
          </div>
        </div>

        {/* Corner decorations */}
        <div
          style={{
            position: "absolute",
            top: 0,
            left: 0,
            width: 0,
            height: 0,
            borderLeft: "80px solid rgba(232, 196, 124, 0.05)",
            borderBottom: "80px solid transparent",
          }}
        />
        <div
          style={{
            position: "absolute",
            bottom: 0,
            right: 0,
            width: 0,
            height: 0,
            borderRight: "80px solid rgba(232, 196, 124, 0.05)",
            borderTop: "80px solid transparent",
          }}
        />
      </div>
    ),
    {
      ...size,
    }
  );
}
