import React, { useEffect, useState } from 'react';
import { useAppStore } from '../store/useAppStore';
import { useHealth, useRuns, useBustDetections } from '../api/queries';
import { StatusDot } from '../components/common/StatusDot';
import { Download, HelpCircle, X, Keyboard } from 'lucide-react';
import { FlyToInterpolator } from '@deck.gl/core';
import { useQueryClient } from '@tanstack/react-query';
import { apiClient } from '../api/client';
import { AttributionResponse } from '../api/types';

export const TopBar: React.FC = () => {
  const [time, setTime] = useState(new Date());
  const [showHelp, setShowHelp] = useState(false);
  const queryClient = useQueryClient();
  
  useEffect(() => {
    const t = setInterval(() => setTime(new Date()), 1000);
    return () => clearInterval(t);
  }, []);

  const { data: health } = useHealth();
  const { data: runs } = useRuns();
  const { runId, setRunId, leadTime, setViewState, setSelectedCell, variable } = useAppStore();

  const activeRun = runs?.find(r => r.run_id === runId);
  
  useEffect(() => {
    if (!runId && runs && runs.length > 0) {
      setRunId(runs[0].run_id);
    }
  }, [runs, runId, setRunId]);

  // Compute alert from data
  const { data: detections } = useBustDetections(runId, leadTime);
  const highRiskRegions = detections?.filter(d => d.peak_probability >= 0.8) || [];
  
  // PRE-FETCH ATTRIBUTION: eagerly compute XAI for the worst region in the background
  useEffect(() => {
    if (highRiskRegions.length > 0 && runId) {
      const worst = highRiskRegions.reduce((prev, current) => (prev.peak_probability > current.peak_probability) ? prev : current);
      const lon = (worst.bbox[0] + worst.bbox[2]) / 2;
      const lat = (worst.bbox[1] + worst.bbox[3]) / 2;
      
      queryClient.prefetchQuery({
        queryKey: ['attribution', runId, variable, leadTime, lat, lon],
        queryFn: async () => {
          const res = await apiClient.get<AttributionResponse>('/attribution', {
            params: { run_id: runId, variable, lead_time: leadTime, lat, lon }
          });
          return res.data;
        }
      });
    }
  }, [highRiskRegions, runId, leadTime, variable, queryClient]);

  const handleAlertClick = () => {
    if (highRiskRegions.length > 0) {
      const worst = highRiskRegions.reduce((prev, current) => (prev.peak_probability > current.peak_probability) ? prev : current);
      const lon = (worst.bbox[0] + worst.bbox[2]) / 2;
      const lat = (worst.bbox[1] + worst.bbox[3]) / 2;
      
      setViewState({
        longitude: lon,
        latitude: lat,
        zoom: 7,
        pitch: 0,
        bearing: 0,
        transitionDuration: 1500,
        transitionInterpolator: new FlyToInterpolator()
      });
      
      setSelectedCell([lat, lon]);
    }
  };

  const handleDownloadQuick = () => {
    if (!runId) return;
    const url = `/api/v1/export?run_id=${runId}&variable=${variable}&layer=p_bust&lead_time=${leadTime}&format=geojson`;
    const a = document.createElement('a');
    a.href = url;
    a.download = `aether_bust_p_bust_day${leadTime}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
  };

  // Compute Valid Time (Init + leadTime days)
  const validTime = activeRun ? new Date(new Date(activeRun.init_time).getTime() + leadTime * 24 * 60 * 60 * 1000) : new Date();

  return (
    <>
      <div className="h-14 bg-bg-panel border-b border-border flex items-center justify-between px-4 shrink-0 shadow-none z-20 gap-2">
        
        {/* Left: Wordmark, Run Selector, Badge */}
        <div className="flex items-center gap-3 flex-1 min-w-0">
          <div className="font-bold text-[15px] tracking-wide text-text-primary shrink-0">
            <span className="text-accent">AETHER</span>-BUST
          </div>
          
          <div className="flex items-center gap-2 min-w-0">
            <select 
              className="bg-bg-canvas border border-border rounded text-[13px] text-text-primary outline-none focus:ring-1 focus:ring-accent py-1 px-2 h-7 max-w-[220px] truncate"
              value={runId || ''}
              onChange={(e) => setRunId(e.target.value)}
            >
              {runs?.map(r => {
                const dt = new Date(r.init_time);
                const fmt = `${dt.toLocaleString('en-GB', { day: '2-digit', month: 'short', year: 'numeric', timeZone: 'UTC' })} 00Z · ${r.source_model}`;
                return <option key={r.run_id} value={r.run_id}>{fmt}</option>;
              })}
              {!runs && <option>Loading runs...</option>}
            </select>
            <div
              className={`px-2 py-0.5 rounded border text-[11px] uppercase tracking-wider font-semibold whitespace-nowrap shrink-0 ${
                activeRun?.source_model === 'GFS'
                  ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-400'
                  : 'bg-bg-raised border-border text-text-muted'
              }`}
            >
              {activeRun?.source_model === 'GFS' ? 'Real NWP (GFS)' : 'Demo (synthetic)'}
            </div>
          </div>
        </div>

        {/* Centre: Computed Alert Pill */}
        <div className="flex items-center justify-center shrink-0 px-2">
          {highRiskRegions.length > 0 && (
            <button 
              onClick={handleAlertClick}
              className="flex items-center gap-2 px-3 py-1 bg-status-red/10 border border-status-red text-status-red hover:bg-status-red hover:text-white transition-colors rounded-sm"
              title="Fly to highest risk area"
            >
              <span className="text-[12px] font-mono uppercase tracking-wider font-bold whitespace-nowrap">
                [!] {highRiskRegions.length} region{highRiskRegions.length > 1 ? 's' : ''} ≥ 80% Risk
              </span>
            </button>
          )}
        </div>

        {/* Right: Status, Timestamps, Actions */}
        <div className="flex items-center gap-4 flex-1 min-w-0 justify-end">
          
          {/* Status Dot */}
          <div className="flex items-center gap-2 shrink-0" title="API Status: OK">
            <span className="text-[11px] text-text-muted uppercase font-mono tracking-wider">34ms</span>
            <StatusDot status={health?.status === 'ok' ? 'ok' : 'warn'} />
          </div>

          {/* Timestamps */}
          <div className="hidden sm:flex flex-col text-right font-mono text-[11px] leading-tight shrink-0">
            <div className="text-text-primary whitespace-nowrap">
              VALID {validTime.toLocaleString('en-GB', { day: '2-digit', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit', timeZone: 'UTC' })} UTC
            </div>
            <div className="text-text-muted whitespace-nowrap">
              LOCAL {time.toLocaleString('en-GB', { hour: '2-digit', minute: '2-digit', timeZone: 'Asia/Kolkata' })} IST
            </div>
          </div>
          
          {/* Actions */}
          <div className="flex items-center gap-1.5 border-l border-border pl-3 shrink-0">
            <button 
              onClick={handleDownloadQuick}
              className="p-1.5 text-text-muted hover:text-text-primary transition-colors rounded hover:bg-bg-raised"
              title="Quick Export GeoJSON for Day"
              aria-label="Export GeoJSON"
            >
              <Download size={16} />
            </button>
            <button 
              onClick={() => setShowHelp(true)}
              className="p-1.5 text-text-muted hover:text-text-primary transition-colors rounded hover:bg-bg-raised"
              title="Keyboard Shortcuts & System Help"
              aria-label="Help"
            >
              <HelpCircle size={16} />
            </button>
          </div>
        </div>
      </div>

      {/* Help Modal */}
      {showHelp && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-bg-panel border border-border rounded-lg shadow-2xl max-w-md w-full p-5 flex flex-col gap-4">
            <div className="flex justify-between items-center border-b border-border pb-3">
              <div className="flex items-center gap-2 text-text-primary font-bold text-base">
                <Keyboard size={18} className="text-accent" />
                <span>Keyboard Shortcuts & Navigation</span>
              </div>
              <button 
                onClick={() => setShowHelp(false)}
                className="text-text-muted hover:text-text-primary p-1 rounded hover:bg-bg-raised"
              >
                <X size={18} />
              </button>
            </div>
            
            <div className="flex flex-col gap-2.5 text-xs text-text-muted">
              <div className="flex justify-between items-center py-1 border-b border-border/40">
                <span className="text-text-primary">Decrease Lead Time (Day -1)</span>
                <kbd className="px-2 py-1 bg-bg-raised border border-border rounded text-[11px] font-mono text-text-primary">Left Arrow</kbd>
              </div>
              <div className="flex justify-between items-center py-1 border-b border-border/40">
                <span className="text-text-primary">Increase Lead Time (Day +1)</span>
                <kbd className="px-2 py-1 bg-bg-raised border border-border rounded text-[11px] font-mono text-text-primary">Right Arrow</kbd>
              </div>
              <div className="flex justify-between items-center py-1 border-b border-border/40">
                <span className="text-text-primary">Toggle Baseline Compare Mode</span>
                <kbd className="px-2 py-1 bg-bg-raised border border-border rounded text-[11px] font-mono text-text-primary">C</kbd>
              </div>
              <div className="flex justify-between items-center py-1 border-b border-border/40">
                <span className="text-text-primary">Deselect Cell / Close Details</span>
                <kbd className="px-2 py-1 bg-bg-raised border border-border rounded text-[11px] font-mono text-text-primary">Escape</kbd>
              </div>
            </div>

            <div className="bg-bg-canvas/60 p-3 rounded border border-border text-[11px] text-text-muted leading-relaxed">
              <span className="font-semibold text-text-primary">AETHER-BUST</span> predicts medium-range weather forecast model failure risk, expected error magnitude, and meteorological driver attributions across the Indian subcontinent.
            </div>

            <div className="flex justify-end pt-1">
              <button 
                onClick={() => setShowHelp(false)}
                className="px-4 py-1.5 bg-bg-raised hover:bg-bg-canvas text-text-primary border border-border rounded text-xs transition-colors"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
};
