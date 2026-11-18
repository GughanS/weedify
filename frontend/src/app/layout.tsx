import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Edge Weed — Mission Console",
  description: "Field-Adaptive Open-Vocabulary Weed Detection Edge Platform",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark">
      <body className="bg-bgDeep text-textWarm antialiased selection:bg-accentAmber/30 selection:text-textWarm">
        {children}
      </body>
    </html>
  );
}

