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
          canvas: '#0e131a', 
          panel: '#151b23', 
          raised: '#1b222c',
          base: '#0B1220',
          elevated: '#1A2740',
          inset: '#0B1118',
        },
        panel: '#151b23',
        inset: '#0B1118',
        base: '#0e131a',
        line: {
          DEFAULT: '#262f3b',
          strong: '#33507A',
        },
        border: { 
          DEFAULT: '#262f3b',
          subtle: '#1e2632',
          strong: '#33507A',
          line: '#262f3b',
        },
        text: { 
          primary: '#e8ecf1', 
          secondary: '#9aa5b4',
          muted: '#9aa5b4',
          ink: '#e8ecf1',
          'ink-dim': '#9aa5b4',
          'ink-subtle': '#6e7a8a',
        },
        ink: {
          DEFAULT: '#e8ecf1',
          dim: '#9aa5b4',
          subtle: '#6e7a8a',
        },
        accent: { 
          DEFAULT: '#4c9be8',
          primary: '#4c9be8',
          focus: '#58A6FF',
        },
        status: { 
          red: '#ef4444', 
          amber: '#f59e0b', 
          sky: '#38bdf8', 
          green: '#34d399',
          crit: '#ef4444',
          warn: '#f59e0b',
          ok: '#34d399',
          info: '#38bdf8',
        },
      },
      borderRadius: {
        DEFAULT: '4px',
        sm: '4px',
        md: '4px',
        lg: '4px',
        xl: '4px',
        '2xl': '4px',
        '3xl': '4px'
      },
      boxShadow: {
        none: 'none',
        popover: '0 8px 24px rgba(0,0,0,0.55)',
      },
    },
  },
  plugins: [],
};
