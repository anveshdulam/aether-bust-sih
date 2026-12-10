import { useAppStore } from '../../store/useAppStore';

export const LayerToggle = () => {
  const { activeRaster, setActiveRaster, opacity, setOpacity } = useAppStore();

  const options: { id: 'confidence' | 'baseline' | 'error' | 'p_bust'; label: string; color: string }[] = [
    { id: 'p_bust', label: 'Bust Probability', color: 'bg-status-red' },
    { id: 'error', label: 'Expected Error', color: 'bg-status-amber' },
    { id: 'confidence', label: 'Model Confidence', color: 'bg-status-sky' },
    { id: 'baseline', label: 'Baseline Anomaly', color: 'bg-status-amber' },
  ];

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-col gap-2">
        <div className="text-[11px] font-semibold text-text-muted uppercase tracking-wider">Map Field Layer</div>
        <div className="flex flex-col gap-1">
          {options.map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => setActiveRaster(opt.id)}
              className={`flex items-center gap-2.5 px-3 py-2 text-[13px] rounded border transition-colors ${
                activeRaster === opt.id
                  ? 'bg-bg-raised border-border-strong text-text-primary font-medium'
                  : 'bg-transparent border-transparent text-text-muted hover:bg-bg-raised/60 hover:text-text-primary'
              }`}
            >
              <div className={`w-2.5 h-2.5 rounded-xs ${opt.color} ${activeRaster !== opt.id ? 'opacity-50' : ''}`} />
              <span>{opt.label}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="flex flex-col gap-2">
        <div className="flex justify-between items-baseline">
          <label htmlFor="raster-opacity" className="text-[11px] font-semibold text-text-muted uppercase tracking-wider">
            Raster Opacity
          </label>
          <div className="text-xs font-mono text-text-primary">{(opacity * 100).toFixed(0)}%</div>
        </div>

        <input
          id="raster-opacity"
          name="opacity"
          type="range"
          min={0}
          max={1}
          step={0.01}
          value={opacity}
          onChange={(e) => setOpacity(parseFloat(e.target.value))}
          className="w-full accent-accent bg-bg-raised h-1 outline-none cursor-pointer"
        />
        <div className="flex gap-1">
          {[25, 50, 75, 100].map((val) => (
            <button
              key={val}
              type="button"
              onClick={() => setOpacity(val / 100)}
              className={`flex-1 py-1 text-[11px] font-mono rounded-xs transition-colors border ${
                Math.round(opacity * 100) === val
                  ? 'bg-bg-raised border-border-strong text-text-primary'
                  : 'bg-bg-inset border-border/50 text-text-muted hover:text-text-primary'
              }`}
            >
              {val}%
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};
