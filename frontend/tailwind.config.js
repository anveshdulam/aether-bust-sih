/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Inter"', 'system-ui', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'monospace'],
      },
      fontSize: {
        '10': ['10px', '14px'],
        '11': ['11px', '15px'],
        '12': ['12px', '16px'],
      },
      colors: {
        bg: {
          canvas: 'rgb(var(--bg-canvas) / <alpha-value>)',
          panel: 'rgb(var(--bg-panel) / <alpha-value>)',
          raised: 'rgb(var(--bg-raised) / <alpha-value>)',
          base: 'rgb(var(--bg-canvas) / <alpha-value>)',
          elevated: 'rgb(var(--bg-raised) / <alpha-value>)',
          inset: 'rgb(var(--bg-inset) / <alpha-value>)',
        },
        panel: 'rgb(var(--bg-panel) / <alpha-value>)',
        inset: 'rgb(var(--bg-inset) / <alpha-value>)',
        base: 'rgb(var(--bg-canvas) / <alpha-value>)',
        line: {
          DEFAULT: 'rgb(var(--border-main) / <alpha-value>)',
          strong: 'rgb(var(--border-strong) / <alpha-value>)',
        },
        border: {
          DEFAULT: 'rgb(var(--border-main) / <alpha-value>)',
          subtle: 'rgb(var(--border-subtle) / <alpha-value>)',
          strong: 'rgb(var(--border-strong) / <alpha-value>)',
          line: 'rgb(var(--border-main) / <alpha-value>)',
        },
        text: {
          primary: 'rgb(var(--text-primary) / <alpha-value>)',
          secondary: 'rgb(var(--text-muted) / <alpha-value>)',
          muted: 'rgb(var(--text-muted) / <alpha-value>)',
          ink: 'rgb(var(--text-primary) / <alpha-value>)',
          'ink-dim': 'rgb(var(--text-muted) / <alpha-value>)',
          'ink-subtle': 'rgb(var(--text-subtle) / <alpha-value>)',
        },
        ink: {
          DEFAULT: 'rgb(var(--text-primary) / <alpha-value>)',
          dim: 'rgb(var(--text-muted) / <alpha-value>)',
          subtle: 'rgb(var(--text-subtle) / <alpha-value>)',
        },
        accent: {
          DEFAULT: 'rgb(var(--accent-main) / <alpha-value>)',
          primary: 'rgb(var(--accent-main) / <alpha-value>)',
          focus: 'rgb(var(--accent-focus) / <alpha-value>)',
        },
        status: {
          red: 'rgb(var(--status-red) / <alpha-value>)',
          amber: 'rgb(var(--status-amber) / <alpha-value>)',
          sky: 'rgb(var(--status-sky) / <alpha-value>)',
          green: 'rgb(var(--status-green) / <alpha-value>)',
          crit: 'rgb(var(--status-red) / <alpha-value>)',
          warn: 'rgb(var(--status-amber) / <alpha-value>)',
          ok: 'rgb(var(--status-green) / <alpha-value>)',
          info: 'rgb(var(--status-sky) / <alpha-value>)',
        },
      },
      borderRadius: {
        DEFAULT: '3px',
        xs: '2px',
        sm: '3px',
        md: '4px',
        lg: '4px',
        xl: '6px',
        '2xl': '6px',
        '3xl': '6px',
      },
      boxShadow: {
        none: 'none',
        popover: '0 8px 24px rgba(0,0,0,0.32)',
      },
    },
  },
  plugins: [],
};
