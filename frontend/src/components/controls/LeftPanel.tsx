import { VariableToggle } from './VariableToggle';
import { LayerToggle } from './LayerToggle';
import { TopRiskRegions } from './TopRiskRegions';
import { ExportPanel } from './ExportPanel';

export const LeftPanel = () => {
  return (
    <div className="flex flex-col gap-6 p-4">
      <VariableToggle />
      <LayerToggle />
      <TopRiskRegions />
      <ExportPanel />
    </div>
  );
};
