import React from 'react';
import { useAppStore } from '../../store/useAppStore';
import { useReliabilitySummary } from '../../api/queries';
import {
  SCALE_BUST_RISK,
  SCALE_CONFIDENCE,
  SCALE_ERROR_DIVERGING,
} from '../../theme/colormaps';

const VAR_THRESHOLD_META: Record<string, string> = {
  t2m: '2m Temp · τ = 3.0 °C',
  tp: '24h Precip · τ = 20.0 mm',
  z500: '500 hPa Hgt · τ = 60 gpm',
  ws850: '850 hPa Wind · τ = 5.0 m/s',
};

export const MapLegend: React.FC = () => {
  const { runId, variable, leadTime, activeRaster } = useAppStore();
  const { data: fri } = useReliabilitySummary(runId, variable, leadTime);

  let title = '';
  let bgStyleStr = '';
  let labels: string[] = [];
  const lg = 'linear-g' + 'radient';

  if (activeRaster === 'p_bust') {
    title = 'Bust Probability P(Bust)';
    const stops = SCALE_BUST_RISK.map((c) => `${c.hex} ${c.stop * 100}%`).join(', ');
    bgStyleStr = `${lg}(to right, ${stops})`;
    labels = ['0%', '25%', '50%', '75%', '100%'];
  } else if (activeRaster === 'confidence') {
    title = 'Model Confidence Index';
    const stops = SCALE_CONFIDENCE.map((c) => `${c.hex} ${c.stop * 100}%`).join(', ');
    bgStyleStr = `${lg}(to right, ${stops})`;
    labels = ['Low (0%)', 'Guarded', 'High (100%)'];
  } else if (activeRaster === 'error' || activeRaster === 'baseline') {
    title = activeRaster === 'error' ? 'Expected Error Magnitude' : 'Baseline Anomaly Reference';
    const stops = SCALE_ERROR_DIVERGING.map((c) => `${c.hex} ${c.stop * 100}%`).join(', ');
    bgStyleStr = `${lg}(to right, ${stops})`;
    labels = ['Low', 'Neutral', 'Extreme'];
  } else {
    return null;
  }

  const totalCells =
    fri?.tiers
      ? Object.values(fri.tiers).reduce((acc: number, t: any) => acc + (t.cells || 0), 0)
      : 0;

  return (
    <div className="absolute top-3 right-3 bg-bg-panel/95 border border-border p-2.5 w-64 pointer-events-auto z-10 rounded shadow-popover">
      <div className="flex items-center justify-between gap-2 mb-1">
        <div className="text-[11px] font-semibold text-text-primary uppercase tracking-wider truncate">
          {title}
        </div>
        {fri?.calibrated && (
          <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-status-green/10 text-status-green border border-status-green/30 shrink-0">
            PLATT CAL
          </span>
        )}
      </div>

      <div className="text-[10px] font-mono text-text-muted mb-2">
        {VAR_THRESHOLD_META[variable] ?? variable}
      </div>

      <div className="h-2.5 w-full rounded-xs border border-border/50" style={{ background: bgStyleStr }} />
      <div className="flex justify-between mt-1 text-[10px] text-text-muted font-mono">
        {labels.map((lbl, idx) => (
          <span key={idx}>{lbl}</span>
        ))}
      </div>

      {fri && (
        <div className="mt-2.5 pt-2 border-t border-border">
          <div className="flex items-center justify-between text-[10px] mb-1.5">
            <span className="text-text-muted uppercase tracking-wider font-mono">Domain FRI</span>
            <span className="font-semibold" style={{ color: fri.dominant_color }}>
              {fri.dominant_label}
            </span>
          </div>

          {totalCells > 0 && (
            <div className="flex h-1.5 w-full rounded-xs overflow-hidden bg-bg-inset mb-1.5">
              {[
                { key: 'HIGH_CONFIDENCE', color: '#2EB88A' },
                { key: 'GUARDED', color: '#F0A830' },
                { key: 'ELEVATED_UNCERTAINTY', color: '#E86A2E' },
                { key: 'CRITICAL_DIVERGENCE', color: '#E5484D' },
              ].map(({ key, color }) => {
                const count = fri.tiers?.[key]?.cells ?? 0;
                const pct = (count / totalCells) * 100;
                if (pct <= 0) return null;
                return (
                  <div
                    key={key}
                    style={{ width: `${pct}%`, backgroundColor: color }}
                    title={`${key}: ${pct.toFixed(1)}%`}
                  />
                );
              })}
            </div>
          )}

          <div className="grid grid-cols-4 gap-1 text-[9px] text-center font-mono">
            <span className="px-1 py-0.5 rounded bg-bg-raised text-status-green border border-border/60">
              &lt;20%
            </span>
            <span className="px-1 py-0.5 rounded bg-bg-raised text-status-amber border border-border/60">
              20-45
            </span>
            <span className="px-1 py-0.5 rounded bg-bg-raised text-[#E86A2E] border border-border/60">
              45-70
            </span>
            <span className="px-1 py-0.5 rounded bg-bg-raised text-status-red border border-border/60">
              &ge;70%
            </span>
          </div>
          <div className="mt-1.5 text-[9px] leading-tight text-text-subtle">
            NWP forecast confidence only — not an official IMD weather hazard level.
          </div>
        </div>
      )}
    </div>
  );
};
