import { useState, useEffect } from 'react';
import { X } from 'lucide-react';
import { useAppStore } from '../../store/useAppStore';
import { useAttribution, useReliabilitySummary } from '../../api/queries';
import { useQueryClient } from '@tanstack/react-query';
import { apiClient } from '../../api/client';
import { AttributionResponse } from '../../api/types';

const BUSTNET_CHANNELS = [
  { code: 't2m', label: '2m Surface Temp (K)' },
  { code: 'tp', label: '24h Accum. Precip (mm)' },
  { code: 'z500', label: '500 hPa Geopotential (gpm)' },
  { code: 'ws850', label: '850 hPa Wind Speed (m/s)' },
  { code: 'cape', label: 'Surface CAPE (J/kg)' },
  { code: 'mslp', label: 'Mean Sea Level Pressure (hPa)' },
  { code: 'z500_anom', label: '500 hPa Height Anomaly' },
  { code: 'shear_850_250', label: 'Deep Bulk Wind Shear (850-250)' },
];

export const AttributionPanel = () => {
  const { runId, variable, leadTime, selectedCell, setSelectedCell } = useAppStore();
  const [placeName, setPlaceName] = useState<string>('');
  const queryClient = useQueryClient();

  const { data: fri } = useReliabilitySummary(runId, variable, leadTime);

  const { data: attr, isLoading } = useAttribution(
    runId,
    variable,
    leadTime,
    selectedCell ? selectedCell[0] : 0,
    selectedCell ? selectedCell[1] : 0,
    !!selectedCell
  );

  // Prefetch all 10 lead days for instant keyboard/scrubber switching.
  useEffect(() => {
    if (selectedCell && runId) {
      for (let day = 1; day <= 10; day++) {
        if (day === leadTime) continue;
        queryClient.prefetchQuery({
          queryKey: ['attribution', runId, variable, day, selectedCell[0], selectedCell[1]],
          queryFn: async () => {
            const res = await apiClient.get<AttributionResponse>('/attribution', {
              params: { run_id: runId, variable, lead_time: day, lat: selectedCell[0], lon: selectedCell[1] },
            });
            return res.data;
          },
        });
      }
    }
  }, [selectedCell, runId, variable, queryClient, leadTime]);

  useEffect(() => {
    if (!attr) {
      setPlaceName('');
      return;
    }
    const fetchPlace = async () => {
      try {
        const res = await fetch(
          `https://nominatim.openstreetmap.org/reverse?format=json&lat=${attr.lat}&lon=${attr.lon}&zoom=10`
        );
        const data = await res.json();
        if (data.address) {
          const addr = data.address;
          const place =
            addr.village ||
            addr.suburb ||
            addr.city_district ||
            addr.city ||
            addr.town ||
            addr.county ||
            addr.state_district ||
            addr.state ||
            'Indian Subcontinent Grid';
          const region = place !== addr.state && addr.state ? addr.state : addr.country;
          setPlaceName(`${place}${region && place !== region ? `, ${region}` : ''}`);
        } else {
          setPlaceName('Offshore / Ocean Grid');
        }
      } catch {
        setPlaceName(`${attr.lat.toFixed(2)}°N, ${attr.lon.toFixed(2)}°E`);
      }
    };
    fetchPlace();
  }, [attr]);

  // Default state before selecting a point: display genuine domain FRI counts & 10-channel spec.
  if (!selectedCell) {
    const tiers = fri?.tiers
      ? [
          { key: 'HIGH_CONFIDENCE', label: 'High Confidence (<20%)', color: 'bg-status-green', data: fri.tiers.HIGH_CONFIDENCE },
          { key: 'GUARDED', label: 'Guarded (20-45%)', color: 'bg-status-amber', data: fri.tiers.GUARDED },
          { key: 'ELEVATED_UNCERTAINTY', label: 'Elevated (45-70%)', color: 'bg-[#E86A2E]', data: fri.tiers.ELEVATED_UNCERTAINTY },
          { key: 'CRITICAL_DIVERGENCE', label: 'Critical (>=70%)', color: 'bg-status-red', data: fri.tiers.CRITICAL_DIVERGENCE },
        ]
      : [];

    return (
      <div className="flex flex-col gap-4 min-h-0 font-mono text-xs">
        <div className="bg-bg-inset border border-border rounded p-3">
          <div className="text-[11px] uppercase tracking-wider text-text-muted border-b border-border pb-1.5 mb-2 flex justify-between">
            <span>Domain Reliability (D{leadTime})</span>
            <span className="text-text-primary">{variable.toUpperCase()}</span>
          </div>
          {tiers.length > 0 ? (
            <div className="flex flex-col gap-2">
              {tiers.map((t) => (
                <div key={t.key} className="flex items-center justify-between gap-2 text-[11px]">
                  <div className="flex items-center gap-2 min-w-0">
                    <span className={`w-2 h-2 rounded-xs shrink-0 ${t.color}`} />
                    <span className="text-text-primary truncate">{t.label}</span>
                  </div>
                  <div className="text-text-muted shrink-0">
                    {Number(t.data?.cells ?? 0).toLocaleString()} ({Number(t.data?.pct ?? 0).toFixed(1)}%)
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="text-text-muted text-[11px]">Loading domain reliability statistics...</div>
          )}
        </div>

        <div className="bg-bg-inset border border-border rounded p-3">
          <div className="text-[11px] uppercase tracking-wider text-text-muted border-b border-border pb-1.5 mb-2">
            Point Attribution (Captum IG)
          </div>
          <p className="font-sans text-xs text-text-muted leading-relaxed mb-3">
            Select any coordinate on the India 0.25° grid or choose a District hub on the left to compute Integrated Gradients across BustNet's synoptic predictors:
          </p>
          <div className="grid grid-cols-1 gap-1 text-[10px] text-text-subtle">
            {BUSTNET_CHANNELS.map((ch) => (
              <div key={ch.code} className="flex justify-between border-b border-border/40 py-0.5">
                <span className="text-text-primary font-semibold">{ch.code}</span>
                <span className="truncate ml-2">{ch.label}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  }

  if (isLoading) {
    return (
      <div className="flex flex-col h-full">
        <div className="text-xs text-text-muted font-mono py-4">
          Computing Captum Integrated Gradients for {selectedCell[0].toFixed(2)}°N, {selectedCell[1].toFixed(2)}°E...
        </div>
      </div>
    );
  }

  if (!attr) {
    return (
      <div className="flex flex-col h-full">
        <div className="text-xs text-text-muted font-mono">No attribution data returned for selected coordinate.</div>
      </div>
    );
  }

  const BASELINE = 0.25;
  let currentBase = BASELINE;
  const waterfallBars = attr.drivers.map((d) => {
    const diff = d.sign === '+' ? d.score : -d.score;
    const start = currentBase;
    const end = Math.min(1, Math.max(0, currentBase + diff));
    currentBase = end;
    return { ...d, start, end, diff };
  });

  return (
    <div className="flex flex-col min-h-0 font-mono text-xs gap-4">
      <div className="bg-bg-inset border border-border rounded p-3">
        <div className="text-[11px] uppercase tracking-wider text-text-muted mb-2 border-b border-border pb-1 flex items-center justify-between">
          <span>Selected Grid Station</span>
          <button
            type="button"
            onClick={() => setSelectedCell(null)}
            className="text-text-muted hover:text-text-primary flex items-center gap-1 text-[10px]"
            title="Clear selection (Esc)"
          >
            <X size={12} /> Clear
          </button>
        </div>
        <div className="grid grid-cols-2 gap-3">
          <div>
            <div className="text-text-subtle text-[10px]">LOCATION</div>
            <div className="font-semibold text-text-primary truncate" title={placeName}>
              {placeName || 'Locating...'}
            </div>
            <div className="text-[10px] text-text-muted mt-0.5">
              {attr.lat.toFixed(2)}°N, {attr.lon.toFixed(2)}°E
            </div>
          </div>
          <div>
            <div className="text-text-subtle text-[10px]">TARGET / LEAD</div>
            <div className="font-semibold text-text-primary">
              {attr.variable} (+{attr.lead_time}d / +{attr.lead_time * 24}h)
            </div>
          </div>
        </div>
      </div>

      <div>
        <div className="text-[11px] uppercase tracking-wider text-text-muted mb-2 border-b border-border pb-1 flex justify-between">
          <span>Integrated Gradients</span>
          <span className="text-text-primary font-semibold">Final: {(currentBase * 100).toFixed(0)}%</span>
        </div>

        <div className="flex flex-col gap-1 mt-2 border-l border-border pl-2">
          <div className="flex justify-between items-center text-[11px] py-0.5">
            <div className="w-24 shrink-0 text-text-muted pr-2 text-right truncate">Baseline</div>
            <div className="flex-1 h-3.5 relative bg-bg-inset rounded-xs overflow-hidden">
              <div
                className="absolute top-0 bottom-0 bg-text-muted/40"
                style={{ left: '0%', width: `${BASELINE * 100}%` }}
              />
            </div>
            <div className="w-11 shrink-0 text-right text-text-muted">{(BASELINE * 100).toFixed(0)}%</div>
          </div>

          {waterfallBars.map((bar, idx) => {
            const isPos = bar.diff > 0;
            const leftEdge = Math.min(bar.start, bar.end) * 100;
            const width = Math.abs(bar.end - bar.start) * 100;

            return (
              <div
                key={bar.channel_code + idx}
                className="flex justify-between items-center text-[11px] py-0.5 hover:bg-bg-raised/60 rounded transition-colors"
              >
                <div className="w-24 shrink-0 text-text-primary pr-2 text-right truncate" title={bar.channel_name || bar.channel_code}>
                  {bar.channel_code.replace('_250', '')}
                </div>
                <div className="flex-1 h-3.5 relative bg-bg-inset rounded-xs overflow-hidden">
                  <div
                    className={`absolute top-0 bottom-0 ${isPos ? 'bg-[#D0702F]' : 'bg-[#2E8B6D]'}`}
                    style={{ left: `${leftEdge}%`, width: `${width}%` }}
                  />
                  {idx > 0 && (
                    <div
                      className="absolute top-0 bottom-0 w-px bg-border-strong"
                      style={{ left: `${bar.start * 100}%` }}
                    />
                  )}
                </div>
                <div className={`w-11 shrink-0 text-right font-medium ${isPos ? 'text-[#D0702F]' : 'text-[#2E8B6D]'}`}>
                  {isPos ? '+' : ''}
                  {(bar.diff * 100).toFixed(0)}%
                </div>
              </div>
            );
          })}

          <div className="flex justify-between items-center text-[11px] py-1 border-t border-border mt-1.5 pt-1.5">
            <div className="w-24 shrink-0 text-text-primary font-bold pr-2 text-right truncate">Final Risk</div>
            <div className="flex-1 h-3.5 relative bg-bg-inset rounded-xs overflow-hidden">
              <div
                className="absolute top-0 bottom-0 bg-status-red"
                style={{ left: '0%', width: `${currentBase * 100}%` }}
              />
            </div>
            <div className="w-11 shrink-0 text-right text-status-red font-bold">
              {(currentBase * 100).toFixed(0)}%
            </div>
          </div>
        </div>
      </div>

      <div>
        <div className="text-[11px] uppercase tracking-wider text-text-muted mb-1.5 border-b border-border pb-1">
          Synoptic Sensitivity Note
        </div>
        <div className="font-sans leading-relaxed text-text-primary text-xs">{attr.narrative}</div>
      </div>

      <div className="text-[10px] font-sans text-text-subtle border-t border-border pt-2 leading-snug">
        Attributions reflect BustNet neural input sensitivity (Captum Integrated Gradients) and indicate feature association, not physical atmospheric causation.
      </div>
    </div>
  );
};
