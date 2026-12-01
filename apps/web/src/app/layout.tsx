export const metadata = {
  title: "NeuroRoute - Adaptive AI Inference Engine",
  description: "An adaptive AI inference platform that creates task-specific computational paths",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="bg-slate-950 text-slate-100 antialiased">{children}</body>
    </html>
  );
}
