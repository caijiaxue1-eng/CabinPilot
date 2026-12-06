"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowRight, CircleAlert, Minus, Plus } from "lucide-react";
import Shell from "./shell";
import CarScene from "./car-scene";
import { useChatSession } from "./chat-session";
import { cabinApi } from "@/lib/api";
import ServiceResultCard from "@/components/service-result";
import { initialState, type CabinState, type ControlField, type Mode, type TraceEvent } from "@/lib/types";

const suggestions = [
  { label: "查询车况", prompt: "请查询当前座舱状态。" },
  { label: "只调风量", prompt: "只把风量调到2档，其他功能不要改变。" },
  { label: "打开车窗", prompt: "打开车窗。" },
];
const speedPresets = [0, 60, 80, 100];
const fanLevels = [0, 1, 2, 3, 4, 5];

const formatTime = (time: string) =>
  new Date(time).toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit", hour12: false });
const formatValue = (value: number) => Number.isInteger(value) ? String(value) : value.toFixed(1);

type RangeFieldProps = {
  field: "speed_kmh" | "battery_soc";
  label: string;
  unit: string;
  value: number;
  max: number;
  disabled: boolean;
  onCommit: (value: number) => void;
};

function RangeField({ field, label, unit, value, max, disabled, onCommit }: RangeFieldProps) {
  const [draft, setDraft] = useState<number | null>(null);
  const current = draft ?? value;

  function commit(next: number) {
    setDraft(null);
    if (next !== value) onCommit(next);
  }

  return (
    <div className="range-field">
      <label className="field-heading" htmlFor={field}>
        {label}<span>{formatValue(current)} <small>{unit}</small></span>
      </label>
      <input
        id={field}
        type="range"
        min={0}
        max={max}
        step={1}
        value={current}
        disabled={disabled}
        onChange={(event) => setDraft(Number(event.currentTarget.value))}
        onPointerUp={(event) => commit(Number(event.currentTarget.value))}
        onPointerCancel={() => setDraft(null)}
        onKeyUp={(event) => {
          if (draft !== null) commit(Number(event.currentTarget.value));
        }}
      />
    </div>
  );
}

function ToggleControl({ label, enabled, disabled, onToggle }: {
  label: string;
  enabled: boolean;
  disabled: boolean;
  onToggle: () => void;
}) {
  return (
    <button className="toggle-control" role="switch" aria-checked={enabled} disabled={disabled} onClick={onToggle}>
      <span>{label}</span><i className="switch-track" aria-hidden="true" />
    </button>
  );
}

export default function Dashboard() {
  const { ready, busy, messages, send, reset } = useChatSession();
  const [state, setState] = useState<CabinState>(initialState);
  const [mode, setMode] = useState<Mode>("demo");
  const [connected, setConnected] = useState<boolean | null>(null);
  const [patchBusy, setPatchBusy] = useState(false);
  const [input, setInput] = useState("");
  const [controlError, setControlError] = useState("");
  const [events, setEvents] = useState<TraceEvent[]>([]);
  const [tab, setTab] = useState<"chat" | "trace">("chat");
  const patchBusyRef = useRef(false);
  const refreshId = useRef(0);
  const chatViewport = useRef<HTMLDivElement>(null);

  const refresh = useCallback(async () => {
    const request = ++refreshId.current;
    try {
      const [vehicle, health, log] = await Promise.all([cabinApi.state(), cabinApi.health(), cabinApi.events()]);
      if (request !== refreshId.current) return;
      setState(vehicle.state);
      setMode(health.mode);
      setConnected(true);
      setEvents(log.events);
    } catch {
      if (request === refreshId.current) setConnected(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = setInterval(() => {
      if (!patchBusyRef.current) void refresh();
    }, 2500);
    return () => clearInterval(timer);
  }, [refresh]);

  useEffect(() => {
    if (tab === "chat" && chatViewport.current) {
      chatViewport.current.scrollTop = chatViewport.current.scrollHeight;
    }
  }, [tab, messages, busy]);

  async function patch(field: ControlField, value: CabinState[ControlField]) {
    if (patchBusyRef.current || !connected) return;
    refreshId.current++;
    patchBusyRef.current = true;
    setPatchBusy(true);
    setControlError("");
    try {
      const result = await cabinApi.patch(field, value);
      setState(result.state);
      setEvents((previous) => [result.event, ...previous].slice(0, 70));
      if (!result.ok) setControlError(result.message);
    } catch (error) {
      setControlError(error instanceof Error ? error.message : "控制失败");
    } finally {
      patchBusyRef.current = false;
      setPatchBusy(false);
      void refresh();
    }
  }

  const chatDisabled = !ready || !connected || busy;

  async function submit(text = input) {
    const prompt = text.trim();
    if (!prompt || chatDisabled) return;
    setInput("");
    setTab("chat");
    const trace = await send(prompt);
    if (trace) setEvents((previous) => [...trace, ...previous].slice(0, 70));
    void refresh();
  }

  function resetThread() {
    reset();
    setInput("");
    setTab("chat");
  }

  const controlsDisabled = !connected || patchBusy;
  const temperature = state.climate_temperature_c;

  return (
    <Shell connected={connected} mode={mode}>
      <div className="page-heading"><h1>座舱控制台</h1></div>
      {connected === false && (
        <div className="notice error" role="alert">
          <CircleAlert size={16} aria-hidden="true" />
          <span>后端未连接。请在项目根目录启动 <code>python -m uvicorn app.web_api.main:app --port 8000</code>。</span>
        </div>
      )}

      <CarScene state={state} connected={connected === true} />

      <div className="workspace">
        <section className="panel controls" aria-labelledby="controls-title">
          <h2 id="controls-title">手动控制</h2>

          <div className="control-section">
            <h3>模拟输入</h3>
            <div className="control-pair">
              <RangeField field="speed_kmh" label="模拟车速" unit="km/h" value={state.speed_kmh} max={300}
                disabled={controlsDisabled} onCommit={(value) => void patch("speed_kmh", value)} />
              <RangeField field="battery_soc" label="模拟电量" unit="%" value={state.battery_soc} max={100}
                disabled={controlsDisabled} onCommit={(value) => void patch("battery_soc", value)} />
            </div>
            <div className="preset-group" role="group" aria-label="常用模拟车速">
              <span>常用车速</span>
              {speedPresets.map((speed) => (
                <button key={speed} className="button small" aria-pressed={state.speed_kmh === speed}
                  disabled={controlsDisabled} onClick={() => void patch("speed_kmh", speed)}>
                  {speed}
                </button>
              ))}
              <span className="preset-unit">km/h</span>
            </div>
          </div>

          <div className="control-section cabin-settings">
            <h3>座舱设置</h3>
            <div className="control-pair">
              <div className="vehicle-control">
                <span className="field-label">空调温度</span>
                <div className="stepper" role="group" aria-label="调节空调温度">
                  <button type="button" aria-label="降低温度" disabled={controlsDisabled || temperature <= 16}
                    onClick={() => void patch("climate_temperature_c", Math.max(16, temperature - .5))}>
                    <Minus size={15} aria-hidden="true" />
                  </button>
                  <output>{formatValue(temperature)} °C</output>
                  <button type="button" aria-label="提高温度" disabled={controlsDisabled || temperature >= 32}
                    onClick={() => void patch("climate_temperature_c", Math.min(32, temperature + .5))}>
                    <Plus size={15} aria-hidden="true" />
                  </button>
                </div>
              </div>

              <div className="vehicle-control">
                <span className="field-label">风量</span>
                <div className="segmented fan-control" role="group" aria-label="风量档位">
                  {fanLevels.map((level) => (
                    <button key={level} aria-label={`${level}档风量`} aria-pressed={state.fan_speed === level}
                      disabled={controlsDisabled} onClick={() => void patch("fan_speed", level)}>{level}</button>
                  ))}
                </div>
              </div>
            </div>

            <div className="circulation-row">
              <span className="field-label">空气循环</span>
              <div className="segmented" role="group" aria-label="空气循环">
                <button aria-pressed={state.circulation_mode === "inner"} disabled={controlsDisabled}
                  onClick={() => void patch("circulation_mode", "inner")}>内循环</button>
                <button aria-pressed={state.circulation_mode === "outer"} disabled={controlsDisabled}
                  onClick={() => void patch("circulation_mode", "outer")}>外循环</button>
              </div>
            </div>

            <div className="control-pair">
              <ToggleControl label="前挡风除雾" enabled={state.front_defrost} disabled={controlsDisabled}
                onToggle={() => void patch("front_defrost", !state.front_defrost)} />
              <ToggleControl label="车窗" enabled={state.windows_open} disabled={controlsDisabled}
                onToggle={() => void patch("windows_open", !state.windows_open)} />
            </div>
          </div>
          {controlError && (
            <div className="notice error control-error" role="alert">
              <CircleAlert size={16} aria-hidden="true" /><span>{controlError}</span>
            </div>
          )}
        </section>

        <section className="panel assistant-panel" aria-labelledby="assistant-title">
          <div className="assistant-heading">
            <h2 id="assistant-title">座舱助手</h2>
            <button className="button small new-thread" disabled={!ready || busy} onClick={resetThread}>
              <Plus size={14} aria-hidden="true" /> 新会话
            </button>
          </div>
          <div className="assistant-tabs" role="group" aria-label="助手视图">
            <button aria-pressed={tab === "chat"} onClick={() => setTab("chat")}>对话</button>
            <button aria-pressed={tab === "trace"} onClick={() => setTab("trace")}>执行轨迹</button>
          </div>

          {tab === "chat" ? (
            <div className="chat-viewport" ref={chatViewport} role="log" aria-label="对话内容">
              {messages.length === 0 && (
                <div className="chat-empty">
                  <p>你好，想调整什么？</p>
                  <span>可以查询车况，或直接说出要调整的设备。</span>
                </div>
              )}
              {messages.map((message) => (
                <div className={message.from === "user" ? "message user-message" : "message"} key={message.id}>
                  <div className="message-meta">
                    <span>{message.from === "user" ? "你" : "CabinPilot"}</span>
                    <time dateTime={message.time}>{formatTime(message.time)}</time>
                  </div>
                  <div className="message-body">{message.text}</div>
                  {message.serviceResults?.map((item, index) => <ServiceResultCard key={index} result={item}
                    onSelect={!chatDisabled && message === messages.at(-1) && item.data.field !== "waypoint"
                      ? (place) => { if (place.choice) void submit(`选第${place.choice}个`); }
                      : undefined} />)}
                </div>
              ))}
              {busy && <div className="request-status">正在处理…</div>}
            </div>
          ) : (
            <div className="chat-viewport" aria-label="执行轨迹">
              {events.length === 0 ? (
                <p className="empty-trace">暂无记录。发送指令或手动操作后可查看执行结果。</p>
              ) : (
                <ul className="trace-list">
                  {events.map((event) => (
                    <li key={event.id} className="trace-item">
                      <span className={`trace-status ${event.status}`}>
                        {event.status === "success" ? "完成" : event.status === "denied" ? "拦截" : "请求"}
                      </span>
                      <div className="trace-entry">
                        <div><strong>{event.label}</strong><time dateTime={event.time}>{formatTime(event.time)}</time></div>
                        {event.detail && <p>{event.detail}</p>}
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}

          <form className="chat-form" onSubmit={(event) => { event.preventDefault(); void submit(); }}>
            <div className="suggestions">
              {suggestions.map(({ label, prompt }) => (
                <button key={label} type="button" className="button small" disabled={chatDisabled}
                  onClick={() => void submit(prompt)}>{label}</button>
              ))}
            </div>
            <div className="composer">
              <textarea
                aria-label="输入座舱指令"
                placeholder="输入座舱指令"
                rows={2}
                value={input}
                disabled={chatDisabled}
                onChange={(event) => setInput(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                    event.preventDefault();
                    void submit();
                  }
                }}
              />
              <button className="button primary" type="submit" disabled={!input.trim() || chatDisabled}>
                发送 <ArrowRight size={15} aria-hidden="true" />
              </button>
            </div>
          </form>
        </section>
      </div>
    </Shell>
  );
}
