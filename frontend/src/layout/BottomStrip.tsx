import React from 'react';
import { useAppStore } from '../store/useAppStore';

export const BottomStrip: React.FC = () => {
  const { viewState, activeRaster, selectedCell, isChatOpen, setIsChatOpen } = useAppStore();

  return (
    <div className="h-7 bg-bg-panel border-t border-border flex items-center px-4 justify-between shrink-0 text-[11px] text-text-muted font-mono tracking-wide z-20">
      <div className="flex items-center gap-4 min-w-0 truncate">
        <div className="flex items-center gap-2 shrink-0">
          <span>
            {viewState.latitude.toFixed(2)}°N {viewState.longitude.toFixed(2)}°E
          </span>
          <span className="text-border">|</span>
          <span>Zoom: {viewState.zoom.toFixed(1)}</span>
          <span className="text-border">|</span>
          <span>Layer: {activeRaster}</span>
          {selectedCell && (
            <>
              <span className="text-border">|</span>
              <span className="text-accent">
                Pinned: {selectedCell[0].toFixed(2)}°N, {selectedCell[1].toFixed(2)}°E
              </span>
            </>
          )}
        </div>
      </div>
      <div className="flex items-center gap-3 text-text-subtle shrink-0">
        <span>India 0.25° Domain</span>
        <span className="text-border">|</span>
        <span>ONNX Runtime</span>
        <span className="text-border">|</span>
        <button
          type="button"
          onClick={() => setIsChatOpen(!isChatOpen)}
          className="text-text-muted hover:text-accent transition-colors"
        >
          {isChatOpen ? 'Hide Analyst' : 'Analyst Console'}
        </button>
      </div>
    </div>
  );
};
