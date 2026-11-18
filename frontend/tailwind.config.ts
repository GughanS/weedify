import type { Config } from "tailwindcss";

const config: Config = {
  darkMode: "class",
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        bgDeep: "#121B16",
        panel: "#1C2920",
        panelBorder: "#273A2E",
        accentAmber: "#E3A23C",
        signalGreen: "#6FBF8B",
        alertClay: "#C9594A",
        textWarm: "#F1EEE3",
        textMuted: "#9CAE9F",
      },
      fontFamily: {
        mono: ["Space Grotesk", "monospace"],
        sans: ["IBM Plex Sans", "sans-serif"],
        heading: ["Space Grotesk", "sans-serif"],
      },
      boxShadow: {
        subtle: "0 1px 3px 0 rgba(0, 0, 0, 0.4)",
      },
    },
  },
  plugins: [],
};

export default config;
