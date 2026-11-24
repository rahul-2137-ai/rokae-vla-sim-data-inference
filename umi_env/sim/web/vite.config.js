import { defineConfig } from 'vite';
export default defineConfig({
  base: './',
  build: { target: 'es2022', chunkSizeWarningLimit: 4000 },
  optimizeDeps: { exclude: ['@mujoco/mujoco'] },
  server: { host: '127.0.0.1', port: 8790, allowedHosts: true },
  preview: { host: '127.0.0.1', port: 8790, allowedHosts: true },
});
