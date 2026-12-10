import React, { useEffect, useState } from 'react';
import { Pause, Play } from 'lucide-react';
import { useAppStore } from '../../store/useAppStore';

export const ScrubberBar: React.FC = () => {
  const { runId, leadTime, setLeadTime } = useAppStore();
  const [playing, setPlaying] = useState(false);
  const [riskyDays, setRiskyDays] = useState<number[]>([]);

  useEffect(() => {
    if (!runId) return;
    let mounted = true;

    Promise.all(
      Array.from({ length: 10 }, (_, i) => i + 1).map((day) =>
        fetch(`/api/v1/bust-detections?run_id=${runId}&lead_time=${day}`)
          .then((res) => res.json())
          .then((data) => ({
            day,
            hasRisk: data.items?.some((d: any) => d.peak_probability >= 0.8),
          }))
          .catch(() => ({ day, hasRisk: false }))
      )
    ).then((results) => {
      if (!mounted) return;
      setRiskyDays(results.filter((r) => r.hasRisk).map((r) => r.day));
    });

    return () => {
      mounted = false;
    };
  }, [runId]);

  useEffect(() => {
    if (!playing) return;
    const interval = window.setInterval(() => {
      setLeadTime(leadTime >= 10 ? 1 : leadTime + 1);
    }, 900);
    return () => clearInterval(interval);
  }, [playing, leadTime, setLeadTime]);

  return (
    <div className="absolute bottom-3 left-0 right-0 px-4 md:px-10 z-20 pointer-events-none">
      <div className="bg-bg-panel/95 border border-border rounded px-3.5 py-2.5 shadow-popover pointer-events-auto max-w-3xl mx-auto">
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={() => setPlaying(!playing)}
            className="w-8 h-8 shrink-0 bg-bg-raised border border-border rounded flex items-center justify-center text-accent hover:bg-bg-canvas transition-colors"
            title={playing ? 'Pause forecast loop' : 'Play 10-day forecast loop'}
            aria-label={playing ? 'Pause forecast loop' : 'Play 10-day forecast loop'}
          >
            {playing ? <Pause size={14} /> : <Play size={14} />}
          </button>

          <div className="flex-1 min-w-0 flex flex-col gap-1">
            <div className="flex items-center justify-between gap-1">
              {Array.from({ length: 10 }, (_, i) => i + 1).map((day) => {
                const active = day === leadTime;
                const highRisk = riskyDays.includes(day);
                return (
                  <button
                    key={day}
                    type="button"
                    onClick={() => {
                      setPlaying(false);
                      setLeadTime(day);
                    }}
                    className={`flex-1 py-0.5 rounded-xs text-[10px] font-mono transition-colors flex flex-col items-center ${
                      active
                        ? 'bg-accent text-white font-semibold'
                        : 'text-text-muted hover:bg-bg-raised hover:text-text-primary'
                    }`}
                  >
                    <span>D{day}</span>
                    <span
                      className={`w-1.5 h-1.5 rounded-full mt-0.5 ${
                        highRisk
                          ? active
                            ? 'bg-white'
                            : 'bg-status-red'
                          : 'bg-transparent'
                      }`}
                    />
                  </button>
                );
              })}
            </div>

            <input
              id="lead-time-scrubber"
              name="leadTime"
              aria-label="Forecast lead time day"
              type="range"
              min={1}
              max={10}
              step={1}
              value={leadTime}
              onChange={(e) => {
                setPlaying(false);
                setLeadTime(parseInt(e.target.value, 10));
              }}
              className="w-full h-1 accent-accent cursor-pointer"
            />
          </div>

          <div className="shrink-0 font-mono text-right pl-2 border-l border-border">
            <div className="text-xs font-bold text-text-primary">DAY {leadTime}</div>
            <div className="text-[10px] text-text-muted">+{leadTime * 24}h UTC</div>
          </div>
        </div>
      </div>
    </div>
  );
};
