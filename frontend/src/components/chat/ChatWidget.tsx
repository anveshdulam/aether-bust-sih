import React, { useState, useRef, useEffect } from 'react';
import { X, Send, Loader2, Compass, Activity, Terminal } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { useAppStore } from '../../store/useAppStore';

interface Message {
  role: 'user' | 'model';
  content: string;
  id: string;
  toolCalls?: { name: string; status: string }[];
}

export function ChatWidget() {
  const { isChatOpen, setIsChatOpen, runId, leadTime, viewState, variable, theme } = useAppStore();
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isTyping]);

  if (!isChatOpen) {
    return null;
  }

  const handleSend = async () => {
    if (!input.trim()) return;

    const userMessage: Message = {
      role: 'user',
      content: input.trim(),
      id: Date.now().toString(),
    };

    setMessages((prev) => [...prev, userMessage]);
    setInput('');
    setIsTyping(true);

    const uiSnapshot = {
      run_id: runId,
      lead_time_day: leadTime,
      variable: variable,
      center_lat: viewState.latitude,
      center_lon: viewState.longitude,
      zoom: viewState.zoom,
    };

    try {
      const response = await fetch('/api/v1/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: userMessage.content,
          history: messages.map((m) => ({ role: m.role, content: m.content })),
          ui_snapshot: uiSnapshot,
        }),
      });

      if (!response.ok) throw new Error('Failed to fetch chat stream');

      const reader = response.body?.getReader();
      const decoder = new TextDecoder();
      if (!reader) return;

      const botMessageId = (Date.now() + 1).toString();
      let accumulatedText = '';
      let toolCalls: { name: string; status: string }[] = [];
      let sseBuffer = '';

      setMessages((prev) => [
        ...prev,
        { role: 'model', content: '', id: botMessageId, toolCalls: [] },
      ]);

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        sseBuffer += decoder.decode(value, { stream: true });
        const lines = sseBuffer.split('\n');
        sseBuffer = lines.pop() ?? '';

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            const dataString = line.substring(6);
            if (!dataString.trim()) continue;

            try {
              const data = JSON.parse(dataString);

              if (data.type === 'token') {
                accumulatedText += data.content;
                setMessages((prev) =>
                  prev.map((m) => (m.id === botMessageId ? { ...m, content: accumulatedText } : m))
                );
              } else if (data.type === 'tool_start') {
                toolCalls.push({ name: data.name, status: 'running' });
                setMessages((prev) =>
                  prev.map((m) => (m.id === botMessageId ? { ...m, toolCalls: [...toolCalls] } : m))
                );
              } else if (data.type === 'tool_end') {
                toolCalls = toolCalls.map((tc) =>
                  tc.name === data.name ? { ...tc, status: 'done' } : tc
                );
                setMessages((prev) =>
                  prev.map((m) => (m.id === botMessageId ? { ...m, toolCalls: [...toolCalls] } : m))
                );
              } else if (data.type === 'ui_action') {
                if (data.action === 'set_day' && data.params.day) {
                  useAppStore.getState().setLeadTime(data.params.day);
                } else if (data.action === 'set_layer' && data.params.layer) {
                  useAppStore.getState().setActiveRaster(data.params.layer);
                } else if (data.action === 'fly_to' && data.params.lat && data.params.lon) {
                  useAppStore.getState().setViewState({
                    ...viewState,
                    latitude: data.params.lat,
                    longitude: data.params.lon,
                    zoom: data.params.zoom || 6.0,
                  });
                } else if (data.action === 'select_point' && data.params.lat && data.params.lon) {
                  useAppStore.getState().setSelectedCell([data.params.lat, data.params.lon]);
                }
              } else if (data.type === 'error') {
                accumulatedText += `\n\n**Error:** ${data.content}`;
                setMessages((prev) =>
                  prev.map((m) => (m.id === botMessageId ? { ...m, content: accumulatedText } : m))
                );
              } else if (data.type === 'done') {
                break;
              }
            } catch (e) {
              console.error('Failed to parse SSE JSON:', dataString);
            }
          }
        }
      }
    } catch (error) {
      console.error(error);
      setMessages((prev) => [
        ...prev,
        {
          role: 'model',
          content: 'Unable to reach the AETHER analyst service.',
          id: Date.now().toString(),
        },
      ]);
    } finally {
      setIsTyping(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div
      role="dialog"
      aria-label="AETHER Meteorological Analyst"
      className="fixed bottom-10 right-4 w-96 max-w-[calc(100vw-2rem)] max-h-[calc(100vh-5rem)] h-[560px] bg-bg-panel border border-border rounded shadow-popover flex flex-col z-50 overflow-hidden"
    >
      {/* Header */}
      <div className="flex items-center justify-between px-4 py-2.5 bg-bg-raised border-b border-border">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-7 h-7 bg-accent/15 border border-accent/40 rounded flex items-center justify-center shrink-0">
            <Terminal size={14} className="text-accent" />
          </div>
          <div className="min-w-0">
            <h3 className="text-xs font-bold uppercase tracking-wider text-text-primary truncate">
              AETHER Analyst
            </h3>
            <p className="text-[10px] font-mono text-text-muted truncate">
              NWP Diagnostic & Map Control
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => setIsChatOpen(false)}
          className="p-1 hover:bg-bg-canvas text-text-muted hover:text-text-primary rounded transition-colors shrink-0"
          title="Close analyst drawer"
          aria-label="Close chat"
        >
          <X size={16} />
        </button>
      </div>

      {/* Messages Area */}
      <div className="flex-1 overflow-y-auto p-3.5 space-y-3 bg-bg-inset min-h-0 text-text-primary">
        {messages.length === 0 && (
          <div className="h-full flex flex-col items-center justify-center text-center space-y-2 px-3 py-6">
            <div className="text-xs font-mono uppercase tracking-wider text-text-muted">
              Ready for diagnostic queries
            </div>
            <p className="text-xs text-text-muted max-w-[270px] leading-relaxed">
              Query hotspots across lead days 1–10, verify active GFS provenance, or navigate directly to a coordinate for Integrated Gradients attribution.
            </p>
          </div>
        )}

        {messages.map((msg) => (
          <div key={msg.id} className={`flex flex-col ${msg.role === 'user' ? 'items-end' : 'items-start'}`}>
            {msg.role === 'model' && msg.toolCalls && msg.toolCalls.length > 0 && (
              <div className="flex flex-col space-y-1 mb-1 ml-1">
                {msg.toolCalls.map((tc, idx) => (
                  <div key={idx} className="flex items-center space-x-1.5 text-[10px] text-text-muted font-mono">
                    {tc.status === 'running' ? (
                      <Loader2 size={10} className="animate-spin text-accent" />
                    ) : (
                      <div className="w-1.5 h-1.5 rounded-full bg-status-green" />
                    )}
                    <span>{tc.status === 'done' ? `${tc.name} · complete` : `Running ${tc.name}...`}</span>
                  </div>
                ))}
              </div>
            )}

            <div
              className={`max-w-[310px] px-3 py-2 rounded text-xs leading-relaxed break-words overflow-hidden ${
                msg.role === 'user'
                  ? 'bg-accent text-white'
                  : 'bg-bg-panel text-text-primary border border-border'
              }`}
            >
              {msg.role === 'user' ? (
                <div className="whitespace-pre-wrap break-words">{msg.content}</div>
              ) : (
                <div
                  className={`prose prose-xs max-w-none overflow-x-auto break-words [&>p]:mb-2 [&>p:last-child]:mb-0 [&>ul]:pl-4 [&>ul]:list-disc [&>ol]:pl-4 [&>ol]:list-decimal ${
                    theme === 'dark' ? 'prose-invert' : ''
                  }`}
                >
                  <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.content}</ReactMarkdown>
                </div>
              )}
            </div>
          </div>
        ))}
        {isTyping && (
          <div className="flex items-center gap-2 ml-1 text-[11px] font-mono text-text-muted">
            <Loader2 size={12} className="animate-spin text-accent" />
            <span>Querying model state...</span>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      {/* Quick Prompts */}
      <div className="px-3 py-2 bg-bg-raised border-t border-border flex flex-col gap-1 shrink-0">
        <div className="flex flex-col gap-1">
          <button
            type="button"
            onClick={() => setInput('Find the highest risk hotspot for Day 7')}
            className="text-[11px] px-2.5 py-1 rounded bg-bg-panel hover:bg-bg-canvas text-text-muted hover:text-text-primary transition-colors border border-border text-left flex items-center gap-2 truncate"
          >
            <Compass size={12} className="text-accent shrink-0" />
            <span className="truncate">Find Day 7 Hotspots</span>
          </button>
          <button
            type="button"
            onClick={() => {
              if (viewState.latitude && viewState.longitude) {
                setInput(
                  `Why is it flagging a bust at ${viewState.latitude.toFixed(2)}°N, ${viewState.longitude.toFixed(2)}°E on Day ${leadTime}?`
                );
              } else {
                setInput(`Why is it flagging a bust here on Day ${leadTime}?`);
              }
            }}
            className="text-[11px] px-2.5 py-1 rounded bg-bg-panel hover:bg-bg-canvas text-text-muted hover:text-text-primary transition-colors border border-border text-left flex items-center gap-2 truncate"
          >
            <Activity size={12} className="text-accent shrink-0" />
            <span className="truncate">Explain selected coordinate drivers</span>
          </button>
        </div>
      </div>

      {/* Input Area */}
      <div className="p-2.5 bg-bg-panel border-t border-border shrink-0">
        <div className="flex items-end gap-2">
          <textarea
            id="aether-chat-input"
            name="chatMessage"
            aria-label="Ask AETHER meteorological analyst"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Query forecast reliability or navigate..."
            className="flex-1 bg-bg-inset border border-border focus:border-accent focus:ring-1 focus:ring-accent rounded text-xs text-text-primary placeholder:text-text-subtle resize-none py-2 px-2.5 outline-none leading-relaxed"
            rows={1}
            style={{
              height: Math.min(96, Math.max(36, input.split('\n').length * 18 + 18)) + 'px',
            }}
          />
          <button
            type="button"
            onClick={handleSend}
            disabled={!input.trim() || isTyping}
            className="p-2 bg-accent hover:bg-accent/85 disabled:opacity-40 text-white rounded transition-colors shrink-0"
            title="Send query"
            aria-label="Send message"
          >
            <Send size={14} />
          </button>
        </div>
      </div>
    </div>
  );
}
