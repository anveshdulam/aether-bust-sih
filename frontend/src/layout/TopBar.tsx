import React, { useEffect, useState } from 'react';
import { useAppStore } from '../store/useAppStore';
import { useHealth, useRuns, useBustDetections, useSyncLatestGfs } from '../api/queries';
import { StatusDot } from '../components/common/StatusDot';
import { Download, HelpCircle, X, Keyboard, Sun, Moon, MessageSquare, RefreshCw } from 'lucide-react';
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
  const syncGfs = useSyncLatestGfs();
  const [syncNotice, setSyncNotice] = useState<string | null>(null);
  const {
    runId,
    setRunId,
    leadTime,
    setViewState,
    setSelectedCell,
    variable,
    theme,
    toggleTheme,
    isChatOpen,
    setIsChatOpen,
  } = useAppStore();

  const activeRun = runs?.find((r) => r.run_id === runId);

  useEffect(() => {
    if (!runId && runs && runs.length > 0) {
      setRunId(runs[0].run_id);
    }
  }, [runs, runId, setRunId]);

  const { data: detections } = useBustDetections(runId, leadTime);
  const highRiskRegions = detections?.filter((d) => d.peak_probability >= 0.8) || [];

  useEffect(() => {
    if (highRiskRegions.length > 0 && runId) {
      const worst = highRiskRegions.reduce((prev, current) =>
        prev.peak_probability > current.peak_probability ? prev : current
      );
      const lon = (worst.bbox[0] + worst.bbox[2]) / 2;
      const lat = (worst.bbox[1] + worst.bbox[3]) / 2;

      queryClient.prefetchQuery({
        queryKey: ['attribution', runId, variable, leadTime, lat, lon],
        queryFn: async () => {
          const res = await apiClient.get<AttributionResponse>('/attribution', {
            params: { run_id: runId, variable, lead_time: leadTime, lat, lon },
          });
          return res.data;
        },
      });
    }
  }, [highRiskRegions, runId, leadTime, variable, queryClient]);

  const handleAlertClick = () => {
    if (highRiskRegions.length > 0) {
      const worst = highRiskRegions.reduce((prev, current) =>
        prev.peak_probability > current.peak_probability ? prev : current
      );
      const lon = (worst.bbox[0] + worst.bbox[2]) / 2;
      const lat = (worst.bbox[1] + worst.bbox[3]) / 2;

      setViewState({
        longitude: lon,
        latitude: lat,
        zoom: 7,
        pitch: 0,
        bearing: 0,
        transitionDuration: 1500,
        transitionInterpolator: new FlyToInterpolator(),
      });

      setSelectedCell([lat, lon]);
    }
  };

  const handleDownloadQuick = () => {
    if (!runId) return;
    const url = `/api/v1/export?run_id=${runId}&variable=${variable}&layer=p_bust&lead_time=${leadTime}&format=geojson`;
    const a = document.createElement('a');
    a.href = url;
    a.download = `aether_bust_p_bust_day${leadTime}.geojson`;
    document.body.appendChild(a);
    a.click();
    a.remove();
  };

  const handleSyncLatest = async () => {
    try {
      const res = await syncGfs.mutateAsync();
      setRunId(res.run_id);
      setSyncNotice(res.status === 'synced' ? `Synced ${res.run_id}` : 'Up to date');
      window.setTimeout(() => setSyncNotice(null), 4000);
    } catch {
      setSyncNotice('NOAA S3 unreachable');
      window.setTimeout(() => setSyncNotice(null), 4000);
    }
  };

const parseUtcDate = (iso: string) =>
  new Date(/(?:Z|[+-]\d{2}:\d{2})$/i.test(iso) ? iso : `${iso}Z`);

  const validTime = activeRun
    ? new Date(parseUtcDate(activeRun.init_time).getTime() + leadTime * 24 * 60 * 60 * 1000)
    : new Date();

  const initAgeHours = activeRun
    ? Math.max(0, (time.getTime() - parseUtcDate(activeRun.init_time).getTime()) / (1000 * 60 * 60))
    : null;
  const isGfs = activeRun?.source_model === 'GFS';
  const isStaleGfs = isGfs && initAgeHours !== null && initAgeHours > 36;
  const modelUnavailable = Boolean(health && !health.model_loaded);
  const provenanceTooltip = [
    `Source: ${isGfs ? 'NOAA GFS' : 'SYNTHETIC DEMO'}`,
    activeRun ? `Init: ${parseUtcDate(activeRun.init_time).toISOString()}` : null,
    initAgeHours !== null ? `Age: ${initAgeHours.toFixed(1)}h` : null,
    `Model: ${health?.model_lifecycle || (health?.model_loaded ? 'TRAINED_READY' : 'UNKNOWN')}`,
    health?.checkpoint_sha256 ? `SHA256: ${health.checkpoint_sha256.slice(0, 12)}...` : null,
    `Calibration: ${health?.calibration_loaded ? 'Platt active' : 'inactive'}`,
  ]
    .filter(Boolean)
    .join(' | ');

  const latencyLabel = health?.latency_ms ? `${health.latency_ms}ms` : 'API';

  return (
    <>
      <div className="h-12 bg-bg-panel border-b border-border flex items-center justify-between px-3 shrink-0 z-20 gap-2">
        {/* Left: Agency Masthead, Run Selector, Provenance */}
        <div className="flex items-center gap-2 min-w-0">
          <div className="flex items-center gap-2 shrink-0 pr-2.5 border-r border-border">
            <span className="font-mono font-bold text-sm tracking-wide text-text-primary">
              <span className="text-accent">AETHER</span>-BUST
            </span>
            <span className="hidden 2xl:inline text-[10px] font-mono uppercase tracking-wider text-text-subtle">
              NWP Reliability
            </span>
          </div>

          <div className="flex items-center gap-2 min-w-0">
            <label htmlFor="forecast-run-select" className="sr-only">
              Select forecast run
            </label>
            <select
              id="forecast-run-select"
              name="runId"
              className="bg-bg-inset border border-border rounded text-xs font-mono text-text-primary outline-none focus:ring-1 focus:ring-accent py-1 px-2 h-7 max-w-[164px] truncate"
              value={runId || ''}
              onChange={(e) => setRunId(e.target.value)}
            >
              {runs?.map((r) => {
                const dt = parseUtcDate(r.init_time);
                const fmt = `${dt.toLocaleString('en-GB', {
                  day: '2-digit',
                  month: 'short',
                  year: 'numeric',
                  hour: '2-digit',
                  timeZone: 'UTC',
                })}Z · ${r.source_model}`;
                return (
                  <option key={r.run_id} value={r.run_id}>
                    {fmt}
                  </option>
                );
              })}
              {!runs && <option>Loading runs...</option>}
            </select>
            <button
              type="button"
              onClick={handleSyncLatest}
              disabled={syncGfs.isPending}
              className="h-7 px-2 rounded border border-border bg-bg-inset hover:bg-bg-raised hover:border-border-strong text-[10px] font-mono uppercase tracking-wider text-text-muted hover:text-text-primary flex items-center gap-1 shrink-0 transition-colors disabled:opacity-60"
              title={syncNotice || 'Fetch newest 10-day GFS forecast cycle from NOAA S3'}
              aria-label="Sync latest NOAA GFS forecast"
            >
              <RefreshCw size={12} className={syncGfs.isPending ? 'animate-spin text-accent' : ''} />
              <span className="hidden lg:inline">{syncGfs.isPending ? 'Syncing' : syncNotice || 'Sync'}</span>
            </button>
            <div
              title={provenanceTooltip}
              className={`px-2 py-0.5 rounded border text-[10px] font-mono uppercase tracking-wider font-semibold whitespace-nowrap shrink-0 ${
                !isGfs
                  ? 'bg-bg-raised border-border text-text-muted'
                  : isStaleGfs
                    ? 'bg-amber-500/10 border-amber-500/50 text-amber-400'
                    : 'bg-status-green/10 border-status-green/40 text-status-green'
              }`}
            >
              {!isGfs
                ? 'Demo (synthetic)'
                : isStaleGfs
                  ? `GFS · Stale (${Math.round(initAgeHours ?? 0)}h)`
                  : 'GFS · Live'}
            </div>
            {modelUnavailable && (
              <div
                title={health?.load_error || `Lifecycle: ${health?.model_lifecycle || 'UNAVAILABLE'}`}
                className="px-2 py-0.5 rounded border border-status-red/60 bg-status-red/10 text-status-red text-[10px] font-mono uppercase tracking-wider font-semibold whitespace-nowrap shrink-0"
              >
                Model Unavailable
              </div>
            )}
          </div>
        </div>

        {/* Centre: High-Risk Cluster Jump Control */}
        <div className="flex items-center justify-center shrink-0">
          {highRiskRegions.length > 0 && (
            <button
              type="button"
              onClick={handleAlertClick}
              className="flex items-center gap-1.5 px-2.5 py-1 bg-status-red/10 border border-status-red/60 text-status-red hover:bg-status-red hover:text-white transition-colors rounded text-[11px] font-mono uppercase tracking-wider font-semibold whitespace-nowrap"
              title="Fly to highest risk cluster"
            >
              <span>[!] {highRiskRegions.length} region{highRiskRegions.length > 1 ? 's' : ''} &ge; 80%</span>
            </button>
          )}
        </div>

        {/* Right: Health Ping, Valid Time, Analyst & Controls */}
        <div className="flex items-center gap-2.5 shrink-0">
          <div className="hidden md:flex items-center gap-1.5 shrink-0" title="Backend /health ping">
            <span className="text-[11px] text-text-muted font-mono">{latencyLabel}</span>
            <StatusDot status={health?.status === 'ok' ? 'ok' : 'warn'} />
          </div>

          <div className="hidden xl:flex flex-col text-right font-mono text-[10px] leading-tight shrink-0 border-l border-border pl-3">
            <div className="text-text-primary whitespace-nowrap">
              VALID{' '}
              {validTime.toLocaleString('en-GB', {
                day: '2-digit',
                month: 'short',
                year: 'numeric',
                hour: '2-digit',
                minute: '2-digit',
                timeZone: 'UTC',
              })}{' '}
              UTC
            </div>
            <div className="text-text-muted whitespace-nowrap">
              LOCAL{' '}
              {time.toLocaleString('en-GB', {
                hour: '2-digit',
                minute: '2-digit',
                timeZone: 'Asia/Kolkata',
              })}{' '}
              IST
            </div>
          </div>

          <div className="flex items-center gap-1.5 border-l border-border pl-3 shrink-0">
            <button
              type="button"
              onClick={() => setIsChatOpen(!isChatOpen)}
              className={`flex items-center gap-1.5 px-2.5 py-1 rounded border text-xs font-medium transition-colors ${
                isChatOpen
                  ? 'bg-accent text-white border-accent'
                  : 'bg-bg-raised border-border text-text-primary hover:border-border-strong'
              }`}
              title="Open AETHER Meteorological Analyst"
              aria-label="Open AETHER Support"
            >
              <MessageSquare size={14} />
              <span className="hidden sm:inline">Analyst</span>
            </button>

            <button
              type="button"
              onClick={toggleTheme}
              className="p-1.5 text-text-muted hover:text-text-primary transition-colors rounded border border-transparent hover:border-border hover:bg-bg-raised"
              title={theme === 'dark' ? 'Switch to Daylight Chart Theme' : 'Switch to Dark Radar Theme'}
              aria-label="Toggle color theme"
            >
              {theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
            </button>

            <button
              type="button"
              onClick={handleDownloadQuick}
              className="p-1.5 text-text-muted hover:text-text-primary transition-colors rounded border border-transparent hover:border-border hover:bg-bg-raised"
              title="Quick Export GeoJSON for Day"
              aria-label="Export GeoJSON"
            >
              <Download size={15} />
            </button>

            <button
              type="button"
              onClick={() => setShowHelp(true)}
              className="p-1.5 text-text-muted hover:text-text-primary transition-colors rounded border border-transparent hover:border-border hover:bg-bg-raised"
              title="Keyboard Shortcuts & System Help"
              aria-label="Help"
            >
              <HelpCircle size={15} />
            </button>
          </div>
        </div>
      </div>

      {/* Help Modal */}
      {showHelp && (
        <div className="fixed inset-0 bg-black/60 z-50 flex items-center justify-center p-4">
          <div className="bg-bg-panel border border-border rounded shadow-popover max-w-md w-full p-5 flex flex-col gap-4">
            <div className="flex justify-between items-center border-b border-border pb-3">
              <div className="flex items-center gap-2 text-text-primary font-bold text-sm">
                <Keyboard size={17} className="text-accent" />
                <span>Workstation Shortcuts & Scope</span>
              </div>
              <button
                type="button"
                onClick={() => setShowHelp(false)}
                className="text-text-muted hover:text-text-primary p-1 rounded hover:bg-bg-raised"
                aria-label="Close help"
              >
                <X size={16} />
              </button>
            </div>

            <div className="flex flex-col gap-2 text-xs text-text-muted">
              <div className="flex justify-between items-center py-1 border-b border-border/50">
                <span className="text-text-primary">Decrease Lead Time (Day -1)</span>
                <kbd className="px-2 py-0.5 bg-bg-raised border border-border rounded text-[11px] font-mono text-text-primary">
                  Left Arrow
                </kbd>
              </div>
              <div className="flex justify-between items-center py-1 border-b border-border/50">
                <span className="text-text-primary">Increase Lead Time (Day +1)</span>
                <kbd className="px-2 py-0.5 bg-bg-raised border border-border rounded text-[11px] font-mono text-text-primary">
                  Right Arrow
                </kbd>
              </div>
              <div className="flex justify-between items-center py-1 border-b border-border/50">
                <span className="text-text-primary">Toggle Baseline Comparison</span>
                <kbd className="px-2 py-0.5 bg-bg-raised border border-border rounded text-[11px] font-mono text-text-primary">
                  C
                </kbd>
              </div>
              <div className="flex justify-between items-center py-1 border-b border-border/50">
                <span className="text-text-primary">Clear Selected Grid Station</span>
                <kbd className="px-2 py-0.5 bg-bg-raised border border-border rounded text-[11px] font-mono text-text-primary">
                  Escape
                </kbd>
              </div>
            </div>

            <div className="bg-bg-inset p-3 rounded border border-border text-[11px] text-text-muted leading-relaxed">
              <span className="font-semibold text-text-primary">AETHER-BUST</span> estimates medium-range GFS-vs-ERA5 verification discrepancy risk across the Indian 0.25° domain with Platt calibration and Captum Integrated Gradients. Outputs denote model reliability (not physical causality or official IMD weather hazard alerts).
            </div>

            <div className="flex justify-end">
              <button
                type="button"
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
