import "./globals.css";

export const metadata = {
  title: "NeuroRoute — Self-Optimizing AI Inference Engine",
  description:
    "The right intelligence. The right evidence. The right amount of compute.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#060913] text-slate-100 antialiased selection:bg-indigo-500/30 selection:text-indigo-200">
        {children}
      </body>
    </html>
  );
}
