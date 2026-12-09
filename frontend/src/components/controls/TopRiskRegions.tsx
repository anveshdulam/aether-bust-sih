import { useState } from 'react';
import { useAppStore } from '../../store/useAppStore';
import { useBustDetections, useDistrictSummary } from '../../api/queries';
import { FlyToInterpolator } from '@deck.gl/core';

export const TopRiskRegions = () => {
  const { runId, variable, leadTime, setViewState, setSelectedCell } = useAppStore();
  const [mode, setMode] = useState<'districts' | 'blobs'>('districts');
  const { data: detections } = useBustDetections(runId, leadTime);
  const { data: districts } = useDistrictSummary(runId, variable, leadTime);

  const topRegions = detections
    ? [...detections].sort((a, b) => b.peak_probability - a.peak_probability).slice(0, 5)
    : [];

  const topDistricts = districts ? districts.slice(0, 5) : [];

  const handleFlyTo = (lat: number, lon: number) => {
    setViewState({
      latitude: lat,
      longitude: lon,
      zoom: 7,
      pitch: 0,
      bearing: 0,
      transitionDuration: 1500,
      transitionInterpolator: new FlyToInterpolator()
    });
    setSelectedCell([lat, lon]);
  };

  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-semibold text-text-muted uppercase tracking-wider truncate">
          {mode === 'districts' ? 'District Reliability' : 'Top Risk Blobs'}
        </span>
        <div className="flex rounded border border-border overflow-hidden text-[10px] font-mono shrink-0">
          <button
            type="button"
            onClick={() => setMode('districts')}
            className={`px-1.5 py-0.5 transition-colors ${
              mode === 'districts' ? 'bg-accent/20 text-accent' : 'bg-bg-raised text-text-muted hover:text-text-primary'
            }`}
          >
            Districts
          </button>
          <button
            type="button"
            onClick={() => setMode('blobs')}
            className={`px-1.5 py-0.5 transition-colors ${
              mode === 'blobs' ? 'bg-accent/20 text-accent' : 'bg-bg-raised text-text-muted hover:text-text-primary'
            }`}
          >
            Blobs
          </button>
        </div>
      </div>

      {mode === 'districts' ? (
        topDistricts.length === 0 ? (
          <div className="text-sm text-text-muted italic px-1 py-2">Loading district reliability...</div>
        ) : (
          <div className="flex flex-col gap-1">
            {topDistricts.map((d) => (
              <button
                key={d.id}
                onClick={() => handleFlyTo(d.lat, d.lon)}
                className="flex justify-between items-center gap-2 px-3 py-2 text-sm rounded bg-bg-raised hover:bg-bg-raised/80 border border-transparent hover:border-border transition-all text-left group min-w-0"
              >
                <div className="flex flex-col min-w-0">
                  <span className="text-text-primary group-hover:text-accent font-medium transition-colors truncate">
                    {d.district}, {d.state}
                  </span>
                  <span className="text-[10px] text-text-muted truncate">
                    {d.basin} · {d.fri_label}
                  </span>
                </div>
                <div className="text-right shrink-0">
                  <div className="font-mono font-bold text-xs" style={{ color: d.fri_color }}>
                    {(d.peak_p_bust * 100).toFixed(0)}%
                  </div>
                </div>
              </button>
            ))}
          </div>
        )
      ) : topRegions.length === 0 ? (
        <div className="text-sm text-text-muted italic px-1 py-2">No high-risk regions detected.</div>
      ) : (
        <div className="flex flex-col gap-1">
          {topRegions.map((region, idx) => {
            const lon = (region.bbox[0] + region.bbox[2]) / 2;
            const lat = (region.bbox[1] + region.bbox[3]) / 2;

            return (
              <button
                key={`${region.detection_id}-${idx}`}
                onClick={() => handleFlyTo(lat, lon)}
                className="flex justify-between items-center gap-2 px-3 py-2 text-sm rounded bg-bg-raised hover:bg-bg-raised/80 border border-transparent hover:border-border transition-all text-left group min-w-0"
              >
                <div className="flex flex-col min-w-0">
                  <span className="text-text-primary group-hover:text-accent font-medium transition-colors truncate">
                    {lat.toFixed(2)}°N, {lon.toFixed(2)}°E
                  </span>
                  <span className="text-[11px] text-text-muted">Day {leadTime}</span>
                </div>
                <div className="text-right shrink-0">
                  <div className={`font-mono font-bold ${region.peak_probability >= 0.8 ? 'text-status-red' : 'text-status-amber'}`}>
                    {(region.peak_probability * 100).toFixed(0)}%
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
};
