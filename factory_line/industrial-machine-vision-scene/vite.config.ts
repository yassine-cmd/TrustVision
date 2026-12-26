import { defineConfig } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";

// https://vite.dev/config/
export default defineConfig({
  plugins: [viteSingleFile()],
  server: {
    proxy: {
      "/predict": {
        target: "http://127.0.0.1:7860",
        changeOrigin: true,
      },
    },
  },
});
