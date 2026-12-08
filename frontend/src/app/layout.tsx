import type { Metadata } from "next";
import { Inter } from "next/font/google";
import "@/styles/globals.css";
import { Providers } from "./providers";
import { Sidebar } from "@/components/shared/sidebar";

const inter = Inter({ subsets: ["latin"] });

export const metadata: Metadata = {
  title: "NeuroRoute — Self-Optimizing AI Inference",
  description: "Intelligence That Knows How Much Intelligence to Use",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className={inter.className}>
        <Providers>
          <div className="flex h-screen overflow-hidden">
            <Sidebar />
            <main className="flex-1 overflow-y-auto ml-56">
              {children}
            </main>
          </div>
        </Providers>
      </body>
    </html>
  );
}
