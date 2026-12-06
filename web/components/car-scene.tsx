import { LockKeyhole } from "lucide-react";
import type { CabinState } from "@/lib/types";

function formatNumber(value: number) {
  return Number.isInteger(value) ? String(value) : value.toFixed(1);
}

export default function CarScene({ state, connected }: { state: CabinState; connected: boolean }) {
  const restricted = state.speed_kmh >= 80;
  const metrics = [
    { label: "车速", value: formatNumber(state.speed_kmh), unit: "km/h" },
    { label: "空调温度", value: formatNumber(state.climate_temperature_c), unit: "°C" },
    { label: "风量", value: String(state.fan_speed), unit: "档" },
    { label: "电池电量", value: formatNumber(state.battery_soc), unit: "%" },
  ];
  const windowFill = state.windows_open ? "#8dbba3" : "#c9d2cd";

  return (
    <section className="panel overview" aria-labelledby="overview-title">
      <div className="overview-content">
        <div className="overview-heading">
          <h2 id="overview-title">车辆状态</h2>
          {connected && (
            <span className={restricted ? "safety-state restricted" : "safety-state"}>
              <LockKeyhole size={13} aria-hidden="true" />
              {restricted ? "高速开窗受限" : "80 km/h 起限制开窗"}
            </span>
          )}
        </div>
        <dl className="vehicle-metrics">
          {metrics.map(({ label, value, unit }) => (
            <div key={label}>
              <dt>{label}</dt>
              <dd>{connected ? <>{value} <small>{unit}</small></> : "—"}</dd>
            </div>
          ))}
        </dl>
      </div>
      <div className="vehicle-figure">
        <svg
          viewBox="0 0 466 236"
          role="img"
          aria-label={connected
            ? `车辆俯视图，车窗${state.windows_open ? "开启" : "关闭"}，前挡风除雾${state.front_defrost ? "开启" : "关闭"}`
            : "车辆俯视示意图"}
        >
          <g transform="translate(510 -182) rotate(90)">
            <g fill="#aab5af">
              <rect x="184" y="137" width="30" height="82" rx="10" />
              <rect x="386" y="137" width="30" height="82" rx="10" />
              <rect x="184" y="350" width="30" height="82" rx="10" />
              <rect x="386" y="350" width="30" height="82" rx="10" />
            </g>
            <path
              d="M263 69Q300 58 337 69L372 88Q396 107 399 156L406 401Q405 449 380 478L345 497Q300 512 255 497L220 478Q194 449 194 399L201 155Q204 107 228 88Z"
              fill="#eef1ed" stroke="#779185" strokeWidth="3"
            />
            <path d="M254 92Q300 78 346 92M240 466Q300 489 360 466" fill="none" stroke="#b9c7bf" strokeWidth="3" />
            <path d="M236 133Q300 122 364 133L371 203Q300 184 229 203Z"
              fill={state.front_defrost ? "#8dbba3" : "#c9d2cd"} stroke="#81978b" strokeWidth="2.5" />
            <path d="M234 211Q300 193 366 211L373 369Q300 387 227 369Z"
              fill="#fcfdfa" stroke="#a9bab0" strokeWidth="2.5" />
            <g fill={windowFill} stroke="#81978b" strokeWidth="2.5">
              <path d="M210 219L230 213L228 364L210 354Z" />
              <path d="M390 219L370 213L372 364L390 354Z" />
            </g>
            <path d="M228 378Q300 397 372 378L363 443Q300 463 237 443Z"
              fill="#c9d2cd" stroke="#81978b" strokeWidth="2.5" />
            <path d="M266 252H334M266 332H334" fill="none" stroke="#e4eae4" strokeWidth="2.5" />
            {state.front_defrost && (
              <path d="M268 174v-24m32 24v-24m32 24v-24" stroke="#235941" strokeWidth="3" strokeLinecap="round" />
            )}
          </g>
        </svg>
      </div>
    </section>
  );
}
