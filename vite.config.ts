import { defineConfig } from 'vite';
import tailwindcss from 'tailwindcss';
import autoprefixer from 'autoprefixer';

export default defineConfig({
  publicDir: false,
  define: { 'process.env.NODE_ENV': JSON.stringify('production') },
  css: { postcss: { plugins: [tailwindcss(), autoprefixer()] } },
  build: {
    outDir: 'services/web/static/feature',
    emptyOutDir: true,
    lib: { entry: 'services/web/showcase/main.tsx', formats: ['es'], fileName: 'section', cssFileName: 'section' },
  },
});
