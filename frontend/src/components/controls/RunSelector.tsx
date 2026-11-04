import { useAppStore } from '../../store/useAppStore';
import { useRuns } from '../../api/queries';

export const RunSelector = () => {
  const { data: runs, isLoading } = useRuns();
  const { runId, setRunId } = useAppStore();

  if (isLoading) return <div className="text-sm text-text-muted font-mono">Loading runs...</div>;
  if (!runs || runs.length === 0) return <div className="text-sm text-text-muted font-mono">No runs available.</div>;

  return (
    <div className="mb-6">
      <div className="text-[11px] uppercase tracking-widest text-text-muted mb-2 font-mono">Forecast Run</div>
      <div className="flex flex-col gap-1">
        {runs.map(run => (
          <button
            key={run.run_id}
            onClick={() => setRunId(run.run_id)}
            className={`text-left px-3 py-2 text-sm font-mono border rounded transition-colors ${
              runId === run.run_id
                ? 'bg-bg-raised text-text-primary border-accent'
                : 'bg-transparent text-text-muted border-border hover:bg-bg-raised/50 hover:text-text-primary'
            }`}
          >
            <div className="font-semibold text-text-primary">{run.run_id}</div>
            <div className="text-[11px] opacity-70 mt-0.5">{new Date(run.init_time).toLocaleString()}</div>
          </button>
        ))}
      </div>
    </div>
  );
};
