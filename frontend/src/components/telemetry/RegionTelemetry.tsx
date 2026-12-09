import React from 'react';
import { MetricTile } from './MetricTile';
import { ConfidenceByLeadChart } from './ConfidenceByLeadChart';
import { useBaselines, useRunMetrics } from '../../api/queries';
import { useAppStore } from '../../store/useAppStore';

export const RegionTelemetry: React.FC = () => {
  const { runId, variable, leadTime } = useAppStore();
  const { data: baselines } = useBaselines(variable);
  const { data: runMetrics } = useRunMetrics(runId, variable);

  const currentBaseline = baselines?.find(b => b.lead_time === leadTime)?.stats;

  const chartData = runMetrics?.confidence_curve?.length
    ? runMetrics.confidence_curve.map(pt => ({
        lead_time: pt.lead_time,
        confidence: pt.confidence,
      }))
    : Array.from({ length: 10 }).map((_, i) => ({
        lead_time: i + 1,
        confidence: 0,
      }));

  const currentLeadMetrics = runMetrics?.confidence_curve?.find(pt => pt.lead_time === leadTime);
  const bench = runMetrics?.benchmark;

  const rmse = currentBaseline?.mean_rmse !== undefined ? currentBaseline.mean_rmse.toFixed(2) : '—';
  const mae = currentBaseline?.mean_mae !== undefined ? currentBaseline.mean_mae.toFixed(2) : '—';
  const prAuc = bench ? bench.pr_auc.toFixed(3) : '—';
  const brier = bench ? bench.brier.toFixed(3) : '—';
  const flagged = currentLeadMetrics ? currentLeadMetrics.flagged_cells : 0;

  return (
    <div className="flex flex-col gap-4 p-4 border-b border-border">
      <div className="grid grid-cols-2 gap-3">
        <MetricTile label="RMSE / MAE" value={`${rmse} / ${mae}`} />
        <MetricTile label="2023 PR-AUC" value={prAuc} />
        <MetricTile label="2023 Brier" value={brier} />
        <MetricTile label="Flagged Cells" value={`${flagged.toLocaleString()} / 16,384`} />
      </div>
      <ConfidenceByLeadChart data={chartData} />
    </div>
  );
};
