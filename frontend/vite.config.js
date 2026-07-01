import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// En modo desarrollo (npm run dev), las llamadas a /api se redirigen al backend
// FastAPI en el puerto 8000. En producción, FastAPI sirve el build y /api es local.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": "http://localhost:8000",
    },
  },
  build: {
    outDir: "dist",
  },
});
