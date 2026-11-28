import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

// Two pages: the main app (index.html) and the recording mode (record.html, served at /record).
export default defineConfig({
  build: {
    rollupOptions: {
      input: {
        main: fileURLToPath(new URL("./index.html", import.meta.url)),
        record: fileURLToPath(new URL("./record.html", import.meta.url)),
      },
    },
  },
});
