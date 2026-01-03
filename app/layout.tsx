import type { Metadata, Viewport } from "next";
import { Outfit } from "next/font/google";
import "./globals.css";

const outfit = Outfit({
  variable: "--font-outfit",
  subsets: ["latin"],
  weight: ["300", "400", "500", "600"],
});

export const metadata: Metadata = {
  title: "Chewremover - AI Watermark Remover",
  description: "Chew through AI watermarks with neural inpainting. Remove Gemini sparkles, DALL-E signatures, and other AI generator marks from your images.",
  keywords: ["watermark remover", "AI watermark", "LaMa inpainting", "remove watermark", "image editor", "Gemini watermark", "DALL-E watermark"],
  authors: [{ name: "Chewremover" }],
  icons: {
    icon: "/favicon.svg",
    apple: "/favicon.svg",
  },
  openGraph: {
    title: "Chewremover - AI Watermark Remover",
    description: "Chew through AI watermarks with neural inpainting. Fast, local, and free.",
    type: "website",
    images: [
      {
        url: "/og.svg",
        width: 1200,
        height: 630,
        alt: "Chewremover - AI Watermark Remover",
      },
    ],
  },
  twitter: {
    card: "summary_large_image",
    title: "Chewremover - AI Watermark Remover",
    description: "Chew through AI watermarks with neural inpainting. Fast, local, and free.",
    images: ["/og.svg"],
  },
  appleWebApp: {
    capable: true,
    statusBarStyle: "black-translucent",
    title: "Chewremover",
  },
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  maximumScale: 5,
  userScalable: true,
  viewportFit: "cover",
  themeColor: "#1a1814",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&display=swap"
          rel="stylesheet"
        />
      </head>
      <body className={`${outfit.variable} antialiased`}>
        {children}
      </body>
    </html>
  );
}
