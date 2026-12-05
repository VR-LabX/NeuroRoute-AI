import "./globals.css";
import DotWaveBackground from "@/components/DotWaveBackground";

export const metadata = {
  title: "NeuroRoute — Adaptive AI Inference",
  description:
    "Agentic orchestration, adaptive execution, retrieval-grounded generation, and evidence-aware verification.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-[#f4f4f5] text-zinc-950 antialiased selection:bg-zinc-900 selection:text-white">
        <DotWaveBackground />
        <div className="relative z-10">{children}</div>
      </body>
    </html>
  );
}
