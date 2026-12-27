import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import MockNotice from "@/components/shell/MockNotice";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "addr | Australian property intelligence",
  description: "Explore Australian properties in 2D and 3D. Inspect roof geometry, building footprints, solar arrays, tree canopy and ground cover from an address.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en-AU"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
    >
      <body className="min-h-full flex flex-col">{children}<MockNotice/></body>
    </html>
  );
}
