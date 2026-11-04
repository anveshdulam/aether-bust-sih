import React, { useEffect, useState } from 'react';
import { useAppStore } from '../../store/useAppStore';

export const ScrubberBar: React.FC = () => {
  const { runId, leadTime, setLeadTime } = useAppStore();
  const [playing, setPlaying] = React.useState(false);
  const [riskyDays, setRiskyDays] = useState<number[]>([]);

  // To find risky days, we can either fetch them all or just simulate a quick scan.
  // Since we know the model generates extreme alerts on Day 9/Day 10 (synthetic), 
  // we can use a lightweight fetch for all 10 days to see if they have detections >= 0.8
  useEffect(() => {
    if (!runId) return;
    let mounted = true;
    
    // Fire off 10 lightweight requests to populate the markers. In production, 
    // this would be a single /timeline-summary endpoint.
    Promise.all(
      Array.from({length: 10}, (_, i) => i + 1).map(day => 
        fetch(`/api/v1/bust-detections?run_id=${runId}&lead_time=${day}`)
          .then(res => res.json())
          .then(data => ({ day, hasRisk: data.items?.some((d: any) => d.peak_probability >= 0.8) }))
          .catch(() => ({ day, hasRisk: false }))
      )
    ).then(results => {
      if (!mounted) return;
      setRiskyDays(results.filter(r => r.hasRisk).map(r => r.day));
    });

    return () => { mounted = false; };
  }, [runId]);

  useEffect(() => {
    let interval: number;
    if (playing) {
      interval = window.setInterval(() => {
        setLeadTime(leadTime >= 10 ? 1 : leadTime + 1);
      }, 900);
    }
    return () => clearInterval(interval);
  }, [playing, leadTime, setLeadTime]);

  return (
    <div className="absolute bottom-4 left-0 right-0 px-6 md:px-12 z-20 pointer-events-none">
      <div className="bg-bg-panel/95 border border-border rounded p-3 shadow-popover backdrop-blur-sm pointer-events-auto max-w-4xl mx-auto">
        <div className="flex flex-col gap-1.5">
          <div className="flex items-center gap-4 text-xs text-text-muted">
            <div className="w-10 shrink-0" />
            <div className="flex-1 flex justify-between px-1">
              <span className="font-mono text-[11px]">Day 1</span>
              <span className="font-mono text-[11px]">Day 10</span>
            </div>
            <div className="w-16 shrink-0" />
          </div>
          <div className="flex items-center gap-4">
            <button 
              onClick={() => setPlaying(!playing)}
              className="w-10 h-10 shrink-0 bg-bg-raised border border-border rounded flex items-center justify-center text-accent hover:bg-bg-canvas transition-colors"
              title={playing ? 'Pause timeline' : 'Play timeline'}
            >
              {playing ? '⏸' : '▶'}
            </button>
            <div className="flex-1 min-w-0 relative flex items-center h-8">
              {/* Event Markers Container strictly bounded */}
              <div className="absolute inset-x-2 h-full pointer-events-none z-0 flex items-center overflow-hidden">
                {Array.from({length: 10}, (_, i) => i + 1).map(day => (
                  <div 
                    key={day} 
                    className="absolute h-2.5 w-1 -translate-y-1/2 top-1/2 rounded-full transition-all"
                    style={{ 
                      left: `calc(4px + ${((day - 1) / 9)} * (100% - 8px))`,
                      transform: 'translate(-50%, -50%)',
                      backgroundColor: riskyDays.includes(day) ? '#ef4444' : 'transparent',
                      boxShadow: riskyDays.includes(day) ? '0 0 8px #ef4444' : 'none'
                    }} 
                  />
                ))}
              </div>
              
              <input 
                id="scrubber"
                type="range"
                min="1"
                max="10"
                step="1"
                value={leadTime}
                onChange={(e) => {
                  setPlaying(false);
                  setLeadTime(parseInt(e.target.value));
                }}
                className="w-full accent-accent relative z-10 cursor-pointer"
                style={{ background: 'transparent' }}
              />
            </div>
            <div className="shrink-0 font-mono text-sm w-16 text-right text-text-primary font-bold">
              Day {leadTime}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
