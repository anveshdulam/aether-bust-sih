import React, { useState } from 'react';
import { useAppStore } from '../../store/useAppStore';

interface ConfidencePoint {
  lead_time: number;
  confidence: number;
  flagged_cells?: number;
  mean_p_bust?: number;
}

interface ConfidenceByLeadChartProps {
  data: ConfidencePoint[];
}

export const ConfidenceByLeadChart: React.FC<ConfidenceByLeadChartProps> = ({ data }) => {
  const { leadTime, setLeadTime } = useAppStore();
  const [hoveredDay, setHoveredDay] = useState<number | null>(null);

  const normalized = (data.length ? data : Array.from({ length: 10 }, (_, i) => ({ lead_time: i + 1, confidence: 0 }))).map(
    (d) => ({
      ...d,
      confidence: d.confidence <= 1.0 && d.confidence > 0 ? d.confidence * 100 : d.confidence,
    })
  );

  const width = 320;
  const height = 132;
  const padL = 26;
  const padR = 10;
  const padT = 10;
  const padB = 22;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const getX = (idx: number) =>
    padL + (normalized.length > 1 ? (idx / (normalized.length - 1)) * plotW : plotW / 2);
  const getY = (val: number) => padT + (1 - Math.max(0, Math.min(100, val)) / 100) * plotH;

  const pts = normalized.map((d, idx) => ({
    ...d,
    x: getX(idx),
    y: getY(d.confidence),
  }));

  const polylinePoints = pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
  const areaPoints = pts.length
    ? `${pts[0].x.toFixed(1)},${(padT + plotH).toFixed(1)} ${polylinePoints} ${pts[pts.length - 1].x.toFixed(1)},${(padT + plotH).toFixed(1)}`
    : '';

  const inspectDay = hoveredDay ?? leadTime;
  const activePoint = pts.find((p) => p.lead_time === inspectDay) ?? pts[0];

  return (
    <div className="w-full mt-1">
      <div className="flex items-center justify-between gap-2 mb-1.5">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-text-muted">
          10-Day Confidence Horizon
        </span>
        {activePoint && (
          <span className="text-[11px] font-mono text-text-primary">
            D{activePoint.lead_time}: <span className="text-accent font-semibold">{activePoint.confidence.toFixed(1)}%</span>
          </span>
        )}
      </div>

      <div className="bg-bg-inset border border-border rounded p-2">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-[140px] select-none overflow-visible"
          role="img"
          aria-label="10-day forecast confidence horizon chart"
        >
          {[0, 25, 50, 75, 100].map((tick) => {
            const y = getY(tick);
            return (
              <g key={tick}>
                <line
                  x1={padL}
                  y1={y}
                  x2={width - padR}
                  y2={y}
                  stroke="rgb(var(--border-main))"
                  strokeDasharray={tick === 0 ? undefined : '2 3'}
                  strokeWidth={0.8}
                />
                <text
                  x={padL - 5}
                  y={y + 3}
                  textAnchor="end"
                  className="fill-text-subtle font-mono"
                  fontSize={8.5}
                >
                  {tick}
                </text>
              </g>
            );
          })}

          {areaPoints && (
            <polygon points={areaPoints} fill="rgb(var(--accent-main))" fillOpacity={0.12} />
          )}

          {polylinePoints && (
            <polyline
              fill="none"
              stroke="rgb(var(--accent-main))"
              strokeWidth={1.8}
              points={polylinePoints}
            />
          )}

          {activePoint && (
            <line
              x1={activePoint.x}
              y1={padT}
              x2={activePoint.x}
              y2={padT + plotH}
              stroke="rgb(var(--accent-main))"
              strokeDasharray="2 2"
              strokeOpacity={0.55}
              strokeWidth={1}
            />
          )}

          {pts.map((p) => {
            const isSelected = p.lead_time === leadTime;
            const isHovered = p.lead_time === hoveredDay;
            return (
              <g
                key={p.lead_time}
                className="cursor-pointer"
                onMouseEnter={() => setHoveredDay(p.lead_time)}
                onMouseLeave={() => setHoveredDay(null)}
                onClick={() => setLeadTime(p.lead_time)}
              >
                <rect
                  x={p.x - plotW / 20}
                  y={padT}
                  width={plotW / 10}
                  height={plotH + 18}
                  fill="transparent"
                />
                <circle
                  cx={p.x}
                  cy={p.y}
                  r={isSelected || isHovered ? 4 : 2.6}
                  fill={isSelected ? 'rgb(var(--accent-main))' : 'rgb(var(--bg-panel))'}
                  stroke="rgb(var(--accent-main))"
                  strokeWidth={isSelected ? 2 : 1.5}
                />
                <text
                  x={p.x}
                  y={height - 5}
                  textAnchor="middle"
                  fontSize={8.5}
                  className={`font-mono ${
                    isSelected ? 'fill-accent font-bold' : 'fill-text-muted'
                  }`}
                >
                  D{p.lead_time}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
};
