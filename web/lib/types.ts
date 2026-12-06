export type CabinState = {
  speed_kmh: number;
  battery_soc: number;
  climate_temperature_c: number;
  windows_open: boolean;
  fan_speed: number;
  circulation_mode: "inner" | "outer";
  front_defrost: boolean;
};
export type ControlField = keyof CabinState;
export type EventStatus = "success" | "denied" | "info";
export type TraceEvent = {
  id: string; time: string; kind: string;
  label: string; detail: string; status: EventStatus;
};
export type ChatMessage = {
  id: string; from: "user" | "assistant";
  text: string; time: string;
  serviceResults?: ServiceResult[];
};
export type Mode = "demo" | "real";
export type ChatResponse = {
  reply: string; state: CabinState; trace: TraceEvent[];
  memory_used?: {temperature_c?: number; evidence?: string; source?: string} | null;
  service_results?: ServiceResult[];
  intent?: {
    layer: "rule" | "context" | "model" | null;
    decision: string | null;
    rule: string | null;
    shadow: Record<string, unknown> | null;
    model_requests: number;
    input_tokens: number | null;
    output_tokens: number | null;
    total_tokens: number | null;
    cached_input_tokens: number | null;
    http_attempts: number | null;
    latency_seconds: number;
  };
};

export type ServiceName = "plan_route" | "search_places" | "get_weather" | "get_news" | "search_web";
export type ServiceArgs = Record<string, string | number | string[]>;
export type Place = {
  name: string; address: string; lat: number; lon: number; url: string;
  distance_m?: number; choice?: number;
};
export type DrivingRoute = {
  origin: Place; destination: Place; waypoints: Place[]; distance_m: number; duration_s: number;
  coordinates: [number, number][]; map_url: string; coordinate_system?: "gcj02";
};
export type Forecast = {
  date: string; condition: string; max_c: number | null; min_c: number | null; rain_probability: number | null;
};
export type SearchItem = { title: string; url?: string; publisher: string; published_at: string; snippet: string };
export type ServiceResult = {
  kind: ServiceName; label: string; success: boolean; status: "ok" | "clarify" | "handoff" | "unavailable"; message: string;
  source: { name: string; url: string };
  data: Partial<DrivingRoute> & {
    fallback_hint?: string; show_route_example?: boolean;
    candidates?: Place[];
    field?: "origin" | "destination" | "near" | "location" | "waypoint";
    places?: Place[];
    location?: Place; condition?: string; temperature_c?: number; feels_like_c?: number | null;
    humidity?: number | null; wind_kmh?: number | null; observed_at?: string; timezone?: string;
    forecast?: Forecast[]; items?: SearchItem[]; fetched_at?: string;
  };
};
export const initialState: CabinState = {
  speed_kmh: 60, battery_soc: 80, climate_temperature_c: 24,
  windows_open: false, fan_speed: 2, circulation_mode: "outer", front_defrost: false,
};
