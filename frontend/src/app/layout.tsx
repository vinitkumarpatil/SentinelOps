import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "SentinelOps Mission Control",
  description: "Autonomous Multi-Agent Incident Intelligence & Self-Healing Platform",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-obsidian font-sans text-slate-100 antialiased mission-grid">
        {children}
      </body>
    </html>
  );
}
