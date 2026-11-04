import React from 'react';

export const SectionLabel: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <div className="text-[11px] font-semibold tracking-wider uppercase text-text-muted border-b border-border px-4 py-2.5 bg-bg-canvas/40 select-none">
    {children}
  </div>
);
