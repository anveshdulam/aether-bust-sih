import React from 'react';
import { MetricTile } from './MetricTile';
import { ConfidenceByLeadChart } from './ConfidenceByLeadChart';
import { useBaselines, useRunMetrics } from '../../api/queries';
import { useAppStore } from '../../store/useAppStore';

export const RegionTelemetry: React.FC = () => {
  const { runId, variable, leadTime } = useAppStore();
  const { data: baselines } = useBaselines(variable);
  const { data: runMetrics } = useRunMetrics(runId, variable);

  const currentBaseline = baselines?.find((b) => b.lead_time === leadTime)?.stats;

  const chartData = runMetrics?.confidence_curve?.length
    ? runMetrics.confidence_curve.map((pt) => ({
        lead_time: pt.lead_time,
        confidence: pt.confidence,
        flagged_cells: pt.flagged_cells,
        mean_p_bust: pt.mean_p_bust,
      }))
    : Array.from({ length: 10 }).map((_, i) => ({
        lead_time: i + 1,
        confidence: 0,
      }));

  const currentLeadMetrics = runMetrics?.confidence_curve?.find((pt) => pt.lead_time === leadTime);
  const bench = runMetrics?.benchmark;

  const hasBaseline = currentBaseline?.mean_rmse !== undefined && currentBaseline?.mean_mae !== undefined;
  const tile1Label = hasBaseline ? 'CLIM. RMSE / MAE' : `D${leadTime} MEAN P(BUST)`;
  const tile1Value = hasBaseline
    ? `${currentBaseline.mean_rmse.toFixed(1)} / ${currentBaseline.mean_mae.toFixed(1)}`
    : currentLeadMetrics
      ? `${(currentLeadMetrics.mean_p_bust * 100).toFixed(1)}%`
      : '—';

  const prAuc = bench ? bench.pr_auc.toFixed(3) : '—';
  const brier = bench ? bench.brier.toFixed(3) : '—';
  const bssDelta = bench ? Number(bench.bss.toFixed(3)) : undefined;
  const flagged = currentLeadMetrics ? currentLeadMetrics.flagged_cells : 0;

  return (
    <div className="flex flex-col gap-3 p-4 border-b border-border">
      <div className="grid grid-cols-2 gap-2.5">
        <MetricTile label={tile1Label} value={tile1Value} />
        <MetricTile
          label="2023 PR-AUC"
          value={prAuc}
          delta={bssDelta !== undefined ? bssDelta * 100 : undefined}
          deltaLabel="% BSS"
        />
        <MetricTile label="2023 BRIER (CAL)" value={brier} />
        <MetricTile label="FLAGGED CELLS" value={`${flagged.toLocaleString()} / 16,384`} />
      </div>
      <ConfidenceByLeadChart data={chartData} />
    </div>
  );
};
