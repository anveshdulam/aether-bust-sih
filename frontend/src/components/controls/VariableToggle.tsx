import { useAppStore } from '../../store/useAppStore';
import { VarCode } from '../../api/types';

export const VariableToggle = () => {
  const { variable, setVariable } = useAppStore();

  const options: { id: VarCode; label: string; threshold: string }[] = [
    { id: 't2m', label: '2m Temp', threshold: '>3.0°C' },
    { id: 'tp', label: 'Precip', threshold: '>20mm' },
    { id: 'z500', label: '500hPa', threshold: '>60gpm' },
    { id: 'ws850', label: 'Wind 850', threshold: '>5m/s' },
  ];

  return (
    <div className="flex flex-col gap-2">
      <div className="text-[11px] font-semibold text-text-muted uppercase tracking-wider">Target Variable</div>
      <div className="grid grid-cols-2 gap-1.5 bg-bg-inset p-1 rounded border border-border">
        {options.map((opt) => {
          const active = variable === opt.id;
          return (
            <button
              key={opt.id}
              type="button"
              onClick={() => setVariable(opt.id)}
              className={`flex flex-col items-start px-2.5 py-1.5 rounded-sm text-xs transition-colors border ${
                active
                  ? 'bg-bg-panel border-border-strong text-text-primary'
                  : 'bg-transparent border-transparent text-text-muted hover:text-text-primary hover:bg-bg-panel/60'
              }`}
            >
              <div className="flex items-center justify-between w-full">
                <span className="font-semibold">{opt.label}</span>
                <span className="text-[10px] font-mono opacity-75">{opt.id}</span>
              </div>
              <span className="text-[10px] font-mono text-text-subtle">τ {opt.threshold}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
};
