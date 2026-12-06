import type { CabinState, ChatResponse, ControlField, DrivingRoute, TraceEvent, Mode, ServiceName, ServiceArgs, ServiceResult } from "./types";

const API = process.env.NEXT_PUBLIC_CABINPILOT_API || "http://127.0.0.1:8000";

async function jsonRequest<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API}${path}`, {
    ...options,
    headers: { "Content-Type": "application/json", ...options?.headers },
    cache: "no-store",
  });
  const payload: unknown = await response.json().catch(() => ({}));
  if (!response.ok) {
    const err = payload as { detail?: string };
    throw new Error(err.detail || `HTTP ${response.status}`);
  }
  return payload as T;
}
export const cabinApi = {
  health: () => jsonRequest<{ok:boolean;mode:Mode;user_id:string}>("/api/health"),
  state: () => jsonRequest<{state:CabinState}>("/api/vehicle/state"),
  events: () => jsonRequest<{events:TraceEvent[]}>("/api/events"),
  patch: (field:ControlField, value: CabinState[ControlField]) =>
    jsonRequest<{ok:boolean;message:string;state:CabinState;event:TraceEvent}>("/api/vehicle/state", {
      method: "PATCH", body: JSON.stringify({ field, value }),
    }),
  chat: (message:string, thread_id:string) =>
    jsonRequest<ChatResponse>("/api/chat", {method:"POST", body: JSON.stringify({message,thread_id})}),
  service: (service: ServiceName, args: ServiceArgs) =>
    jsonRequest<ServiceResult>("/api/services", {method:"POST", body: JSON.stringify({service,args})}),
  amapPreviewUrl: (coordinates: DrivingRoute["coordinates"]) => {
    const last = coordinates.length - 1;
    const count = Math.min(48, coordinates.length);
    const path = Array.from({length: count}, (_, index) => {
      const [lon, lat] = coordinates[Math.floor(index * last / (count - 1))];
      return `${lon.toFixed(6)},${lat.toFixed(6)}`;
    }).join(";");
    return `${API}/api/services/amap/preview?${new URLSearchParams({path})}`;
  },
  memory: (userId:string) =>
    jsonRequest<{preference:CabinPreference|null}>(`/api/memory/${encodeURIComponent(userId)}`),
  evaluation: () => jsonRequest<{latest:EvalReport|null;reports:EvalReport[]}>("/api/evaluation/summary"),
};
export type EvalReport = {
  name: string;
  created_at: string;
  kind: "vehicle" | "coverage";
  summary: Record<string, unknown>;
};

export type CabinPreference = {
  temperature_c?: number;
  fan_speed?: number | null;
  circulation_mode?: "inner" | "outer" | null;
  source?: string;
  evidence?: string;
  reason?: string;
};
