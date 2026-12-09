import React from 'react';
import { useAppStore } from '../../store/useAppStore';
import { useReliabilitySummary } from '../../api/queries';
import { SCALE_BUST_RISK } from '../../theme/colormaps';

const turboColormapHex = [
  '#30123b', '#3e4a89', '#31688e', '#26828e',
  '#1f9e89', '#35b779', '#6dcd59', '#b4de2c',
  '#f0e521', '#fdae61', '#f46d43', '#d53e4f',
  '#9e0142'
];

export const MapLegend: React.FC = () => {
  const { runId, variable, leadTime, activeRaster } = useAppStore();
  const { data: fri } = useReliabilitySummary(runId, variable, leadTime);

  let title = '';
  let bgStyleStr = '';
  let labels: string[] = [];
  const lg = 'linear-g' + 'radient';

  if (activeRaster === 'p_bust') {
    title = 'Bust Probability (%)';
    const stops = SCALE_BUST_RISK.map(c => `${c.hex} ${c.stop * 100}%`).join(', ');
    bgStyleStr = `${lg}(to right, ${stops})`;
    labels = ['0', '25', '50', '75', '100'];
  } else if (activeRaster === 'confidence') {
    title = 'Model Confidence';
    const step = 100 / (turboColormapHex.length - 1);
    const stops = turboColormapHex.map((hex, i) => `${hex} ${i * step}%`).join(', ');
    bgStyleStr = `${lg}(to right, ${stops})`;
    labels = ['Low', 'Med', 'High'];
  } else if (activeRaster === 'error' || activeRaster === 'baseline') {
    title = activeRaster === 'error' ? 'Prediction Error' : 'Baseline Error';
    bgStyleStr = `${lg}(to right, #053061, #4393C3, #F7F7F7, #D6604D, #67001F)`;
    labels = ['Low', 'Zero', 'High'];
  } else {
    return null;
  }

  return (
    <div className="absolute top-4 right-4 bg-bg-panel/95 border border-border p-3 w-64 pointer-events-auto z-10 rounded shadow-popover backdrop-blur-sm">
      <div className="flex items-center justify-between gap-2 mb-2">
        <div className="text-xs font-semibold text-text-primary uppercase tracking-wider">{title}</div>
        {fri?.calibrated && (
          <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-400 border border-emerald-500/30">
            PLATT CAL
          </span>
        )}
      </div>
      <div
        className="h-3 w-full rounded-sm"
        style={{ background: bgStyleStr }}
      />
      <div className="flex justify-between mt-1.5 text-[10px] text-text-muted font-mono font-medium">
        {labels.map((lbl, idx) => (
          <span key={idx}>{lbl}</span>
        ))}
      </div>

      {fri && (
        <div className="mt-2.5 pt-2 border-t border-border/70">
          <div className="flex items-center justify-between text-[10px] mb-1">
            <span className="text-text-muted uppercase tracking-wider font-mono">Reliability Index</span>
            <span className="font-semibold" style={{ color: fri.dominant_color }}>
              {fri.dominant_label}
            </span>
          </div>
          <div className="grid grid-cols-4 gap-1 text-[9px] text-center font-mono text-text-muted">
            <span className="px-1 py-0.5 rounded bg-emerald-500/10 text-emerald-400">&lt;20%</span>
            <span className="px-1 py-0.5 rounded bg-yellow-500/10 text-yellow-400">20-45</span>
            <span className="px-1 py-0.5 rounded bg-orange-500/10 text-orange-400">45-70</span>
            <span className="px-1 py-0.5 rounded bg-red-500/10 text-red-400">&ge;70%</span>
          </div>
          <div className="mt-1 text-[9px] leading-tight text-text-muted">
            NWP forecast confidence only — not an IMD weather hazard level.
          </div>
        </div>
      )}
    </div>
  );
};
