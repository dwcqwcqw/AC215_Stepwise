import type { Config } from 'tailwindcss';

export default {
  content: ['./services/web/showcase/**/*.{ts,tsx}'],
  corePlugins: { preflight: false },
  theme: {
    extend: {
      colors: {
        background: 'hsl(var(--background) / <alpha-value>)',
        foreground: 'hsl(var(--foreground) / <alpha-value>)',
        landing: { surface: 'rgba(255,255,255,0.10)' },
      },
    },
  },
} satisfies Config;
