/** Tailwind build for mobile_mocap/web (run: npm run build:css) */
module.exports = {
  content: ["../../mobile_mocap/web/index.html", "../../mobile_mocap/web/app.js"],
  theme: {
    extend: {
      colors: {
        ink: { 950: "#07090f", 900: "#0d111b", 850: "#111725", 800: "#161d2e", 700: "#20293f", 600: "#2c3854" },
      },
      boxShadow: { glow: "0 0 24px -4px rgba(34,211,238,.55)" },
      fontFamily: { sans: ["Inter", "system-ui", "-apple-system", "Segoe UI", "Roboto", "sans-serif"] },
    },
  },
  plugins: [],
};
