import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The Python API (python -m demo.server) runs on port 8000; the dev server forwards /api to it.
export default defineConfig({
  // Relative paths, so the same build works at / (local server) and /<repo>/ (GitHub Pages).
  base: './',
  plugins: [react()],
  server: { proxy: { '/api': 'http://127.0.0.1:8000' } },
})
