import React, { useState, useRef, useEffect } from 'react';
import { X, Send, Bot, Loader2 } from 'lucide-react';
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
  const { isChatOpen, setIsChatOpen, runId, leadTime, viewState, variable } = useAppStore();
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
    return (
      <button
        onClick={() => setIsChatOpen(true)}
        className="absolute bottom-10 right-5 w-11 h-11 bg-accent hover:bg-accent/80 text-white rounded-full shadow-popover flex items-center justify-center z-50 transition-colors"
        title="Open AETHER Support"
      >
        <Bot size={24} />
      </button>
    );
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

    // Prepare current UI snapshot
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
        headers: {
          'Content-Type': 'application/json',
        },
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
                  prev.map((m) =>
                    m.id === botMessageId
                      ? { ...m, content: accumulatedText }
                      : m
                  )
                );
              } else if (data.type === 'tool_start') {
                toolCalls.push({ name: data.name, status: 'running' });
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === botMessageId
                      ? { ...m, toolCalls: [...toolCalls] }
                      : m
                  )
                );
              } else if (data.type === 'tool_end') {
                toolCalls = toolCalls.map((tc) =>
                  tc.name === data.name ? { ...tc, status: 'done' } : tc
                );
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === botMessageId
                      ? { ...m, toolCalls: [...toolCalls] }
                      : m
                  )
                );
              } else if (data.type === 'ui_action') {
                // Execute client-side UI action
                if (data.action === 'set_day' && data.params.day) {
                  useAppStore.getState().setLeadTime(data.params.day);
                } else if (data.action === 'set_layer' && data.params.layer) {
                  useAppStore.getState().setActiveRaster(data.params.layer);
                } else if (data.action === 'fly_to' && data.params.lat && data.params.lon) {
                  useAppStore.getState().setViewState({
                    ...viewState,
                    latitude: data.params.lat,
                    longitude: data.params.lon,
                    zoom: data.params.zoom || 6.0
                  });
                } else if (data.action === 'select_point' && data.params.lat && data.params.lon) {
                  useAppStore.getState().setSelectedCell([data.params.lat, data.params.lon]);
                }
              } else if (data.type === 'error') {
                accumulatedText += `\n\n**Error:** ${data.content}`;
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === botMessageId
                      ? { ...m, content: accumulatedText }
                      : m
                  )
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
          content: 'Sorry, I encountered an error connecting to the AETHER backend.',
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
    <div className="absolute bottom-20 right-6 w-96 max-w-[calc(100vw-2rem)] max-h-[calc(100vh-6rem)] h-[580px] bg-bg-panel border border-border rounded-xl shadow-2xl shadow-black/80 flex flex-col z-50 overflow-hidden transition-all duration-200">
      {/* Header */}
      <div className="flex items-center justify-between px-4 py-3 bg-bg-raised border-b border-border">
        <div className="flex items-center space-x-3 min-w-0">
          <div className="relative shrink-0">
            <div className="w-9 h-9 bg-accent/20 border border-accent/40 rounded-full flex items-center justify-center shadow-sm">
              <Bot size={20} className="text-accent" />
            </div>
            <div className="absolute bottom-0 right-0 w-2.5 h-2.5 bg-status-ok border-2 border-bg-raised rounded-full" />
          </div>
          <div className="min-w-0">
            <h3 className="text-sm font-bold text-text-primary leading-tight truncate">AETHER Copilot</h3>
            <p className="text-[11px] text-text-muted truncate">Meteorological Forecast Analyst</p>
          </div>
        </div>
        <button
          onClick={() => setIsChatOpen(false)}
          className="p-1.5 hover:bg-bg-canvas text-text-muted hover:text-text-primary rounded-lg transition-colors shrink-0"
          title="Close chat"
          aria-label="Close chat"
        >
          <X size={18} />
        </button>
      </div>

      {/* Messages Area */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4 bg-bg-canvas/90 min-h-0 text-text-primary">
        {messages.length === 0 && (
          <div className="h-full flex flex-col items-center justify-center text-center space-y-3 px-2 py-6">
            <div className="w-14 h-14 bg-accent/10 border border-accent/20 rounded-full flex items-center justify-center mb-1">
              <Bot size={28} className="text-accent" />
            </div>
            <h4 className="text-text-primary font-semibold text-sm">How can I assist your analysis?</h4>
            <p className="text-xs text-text-muted max-w-[260px] leading-relaxed">
              Ask me to analyze regional bust risks, explain Integrated Gradients drivers, or navigate between lead-time horizons.
            </p>
          </div>
        )}

        {messages.map((msg) => (
          <div
            key={msg.id}
            className={`flex flex-col ${
              msg.role === 'user' ? 'items-end' : 'items-start'
            }`}
          >
            {msg.role === 'model' && msg.toolCalls && msg.toolCalls.length > 0 && (
              <div className="flex flex-col space-y-1 mb-1.5 ml-1">
                {msg.toolCalls.map((tc, idx) => (
                  <div key={idx} className="flex items-center space-x-2 text-[11px] text-text-muted font-mono">
                    {tc.status === 'running' ? (
                      <Loader2 size={11} className="animate-spin text-accent" />
                    ) : (
                      <div className="w-1.5 h-1.5 rounded-full bg-status-ok" />
                    )}
                    <span className="italic">Executing {tc.name}...</span>
                  </div>
                ))}
              </div>
            )}
            
            <div className={`flex ${msg.role === 'user' ? 'flex-row-reverse' : 'flex-row'} items-end gap-2 max-w-full`}>
              {msg.role === 'model' && (
                <div className="w-6 h-6 rounded-full bg-accent/20 border border-accent/40 flex items-center justify-center shrink-0 mb-1">
                   <Bot size={13} className="text-accent" />
                </div>
              )}
              <div
                className={`max-w-[290px] p-3 rounded-lg text-xs leading-relaxed break-words overflow-hidden ${
                  msg.role === 'user'
                    ? 'bg-accent text-white rounded-br-none shadow-sm'
                    : 'bg-bg-raised text-text-primary rounded-bl-none border border-border shadow-sm'
                }`}
              >
                {msg.role === 'user' ? (
                  <div className="whitespace-pre-wrap break-words">{msg.content}</div>
                ) : (
                  <div className="prose prose-invert prose-xs max-w-none overflow-x-auto break-words [&>p]:mb-2 [&>p:last-child]:mb-0 [&>ul]:pl-4 [&>ul]:list-disc [&>ol]:pl-4 [&>ol]:list-decimal [&>table]:border-collapse [&>table]:text-[11px] [&>table]:w-full [&_th]:border [&_th]:border-border [&_th]:p-1 [&_td]:border [&_td]:border-border [&_td]:p-1">
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>
                      {msg.content}
                    </ReactMarkdown>
                  </div>
                )}
              </div>
            </div>
          </div>
        ))}
        {isTyping && (
          <div className="flex items-start gap-2 ml-1 mt-2">
            <div className="w-6 h-6 rounded-full bg-accent/20 border border-accent/40 flex items-center justify-center shrink-0">
              <Bot size={13} className="text-accent" />
            </div>
            <div className="bg-bg-raised px-3 py-2.5 rounded-lg border border-border shadow-sm flex items-center space-x-1.5">
              <div className="w-1.5 h-1.5 bg-accent/80 rounded-full animate-bounce" />
              <div className="w-1.5 h-1.5 bg-accent/80 rounded-full animate-bounce" style={{ animationDelay: '0.2s' }} />
              <div className="w-1.5 h-1.5 bg-accent/80 rounded-full animate-bounce" style={{ animationDelay: '0.4s' }} />
            </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      {/* Suggested Questions */}
      <div className="px-3.5 py-2.5 bg-bg-raised/70 border-t border-border flex flex-col gap-1.5 shrink-0">
        <p className="text-[10px] font-semibold text-text-muted uppercase tracking-wider">Suggested Queries</p>
        <div className="flex flex-col gap-1.5">
          <button
            onClick={() => setInput('Find the highest risk hotspot for Day 7')}
            className="text-xs px-3 py-1.5 rounded bg-bg-canvas hover:bg-bg-raised text-text-muted hover:text-text-primary transition-colors border border-border text-left font-medium flex items-center space-x-2 truncate"
          >
            <span>🔍</span>
            <span className="truncate">Find Day 7 Hotspots</span>
          </button>
          <button
            onClick={() => {
              if (viewState.latitude && viewState.longitude) {
                setInput(`Why is it flagging a bust at ${viewState.latitude.toFixed(2)}°N, ${viewState.longitude.toFixed(2)}°E on Day ${leadTime}?`);
              } else {
                setInput(`Why is it flagging a bust here on Day ${leadTime}?`);
              }
            }}
            className="text-xs px-3 py-1.5 rounded bg-bg-canvas hover:bg-bg-raised text-text-muted hover:text-text-primary transition-colors border border-border text-left font-medium flex items-center space-x-2 truncate"
          >
            <span>🧠</span>
            <span className="truncate">Explain selected location</span>
          </button>
        </div>
      </div>

      {/* Input Area */}
      <div className="p-3 bg-bg-panel border-t border-border shrink-0">
        <div className="flex items-end gap-2">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask AETHER meteorologist..."
            className="flex-1 bg-bg-canvas border border-border focus:border-accent focus:ring-1 focus:ring-accent rounded-lg text-xs text-text-primary placeholder:text-text-muted/60 resize-none py-2 px-3 outline-none transition-all leading-relaxed"
            rows={1}
            style={{
              height: Math.min(100, Math.max(38, input.split('\n').length * 18 + 20)) + 'px'
            }}
          />
          <button
            onClick={handleSend}
            disabled={!input.trim() || isTyping}
            className="p-2.5 bg-accent hover:bg-accent/80 disabled:opacity-40 text-white rounded-lg shadow-sm transition-colors shrink-0"
            title="Send Message"
            aria-label="Send message"
          >
            <Send size={15} />
          </button>
        </div>
      </div>
    </div>
  );
}
