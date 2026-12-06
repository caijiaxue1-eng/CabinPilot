"use client";

import dynamic from "next/dynamic";
import { ArrowUpRight, MapPin } from "lucide-react";
import type { DrivingRoute, Place, ServiceResult } from "@/lib/types";
import { osmRouteExample } from "@/lib/route-example";

const RouteMap = dynamic(() => import("./route-map"), { ssr: false });

function ExternalLink({ url, children }: {url: string; children: React.ReactNode}) {
  return <a href={url} target="_blank" rel="noreferrer">{children}</a>;
}

function formatTime(value: string) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString("zh-CN", {dateStyle:"short", timeStyle:"short"});
}

export default function ServiceResultCard({ result, onSelect }: {
  result: ServiceResult; onSelect?: (place: Place) => void;
}) {
  const {data, source} = result;
  const showingExample = result.status === "unavailable" && data.show_route_example;
  const route = showingExample ? osmRouteExample
    : data.origin && data.destination && data.coordinates?.length && data.map_url ? data as DrivingRoute : null;

  return <article className="service-card">
    <header className="service-card-header">
      <h3>{result.label}</h3>
      <ExternalLink url={source.url}>{source.name} <ArrowUpRight size={12} aria-hidden="true" /></ExternalLink>
    </header>
    <p className={result.status === "unavailable" ? "service-error" : undefined}>{result.message}</p>

    {result.status === "handoff" && data.map_url && (
      <a className="button primary" href={data.map_url} target="_blank" rel="noreferrer">
        在高德地图打开 <ArrowUpRight size={14} aria-hidden="true" />
      </a>
    )}

    {result.status === "unavailable" && data.fallback_hint && data.map_url && (
      <div>
        <a className="button" href={data.map_url} target="_blank" rel="noreferrer">
          在高德查找目的地 <ArrowUpRight size={14} aria-hidden="true" />
        </a>
        <p className="service-footnote">{data.fallback_hint}</p>
      </div>
    )}

    {data.candidates?.length ? <ol className="service-items">
      {data.candidates.map((place) => <li key={`${place.url}-${place.choice}`}>
        <div><strong>{place.choice}. {place.name}</strong><p className="muted">{place.address}</p></div>
        {onSelect && <button type="button" className="button small" onClick={() => onSelect(place)}>选择</button>}
      </li>)}
    </ol> : null}

    {route ? <>
      {showingExample && <p className="service-footnote">
        已保存的演示路线 · OSRM / OpenStreetMap · {osmRouteExample.saved_on}
        {" · 约 "}{(osmRouteExample.distance_m / 1000).toFixed(1)} 公里，{Math.round(osmRouteExample.duration_s / 60)} 分钟
      </p>}
      <div className="route-endpoints">
        <MapPin size={16} aria-hidden="true" />
        <span>{route.origin.name} <span className="muted">→</span> {route.destination.name}</span>
        <ExternalLink url={route.map_url}>{route.coordinate_system === "gcj02" ? "在高德地图查看起终点" : "在地图上查看起终点"} <ArrowUpRight size={12} aria-hidden="true" /></ExternalLink>
      </div>
      {!!route.waypoints?.length && <p className="muted">途经 {route.waypoints.map((place) => place.name).join("、")}</p>}
      <RouteMap route={route} />
      <p className="service-footnote">驾车时间为路线估计。</p>
    </> : null}

    {data.places?.length ? <ul className="service-items">
      {data.places.map((place, index) => <li key={`${place.url}-${index}`}>
        <div>
          <ExternalLink url={place.url}><strong>{place.name}</strong> <ArrowUpRight size={12} aria-hidden="true" /></ExternalLink>
          <p className="muted">{place.address}</p>
        </div>
        {place.distance_m !== undefined && <span className="muted">直线 {place.distance_m} m</span>}
      </li>)}
    </ul> : null}

    {data.temperature_c !== undefined && <>
      <div className="weather-readings">
        {data.feels_like_c != null && <span>体感 {data.feels_like_c}℃</span>}
        {data.humidity != null && <span>湿度 {data.humidity}%</span>}
        {data.wind_kmh != null && <span>风速 {data.wind_kmh} km/h</span>}
      </div>
      <ul className="service-items">
        {data.forecast?.map((day) => <li key={day.date}>
          <span>{day.date} <strong>{day.condition}</strong></span>
          <span className="muted">{day.min_c ?? "—"} 至 {day.max_c ?? "—"}℃{day.rain_probability != null && ` · 降水 ${day.rain_probability}%`}</span>
        </li>)}
      </ul>
    </>}

    {data.items?.length ? <ul className="service-items service-headlines">
      {data.items.map((item) => <li key={item.url || `${item.title}-${item.publisher}-${item.published_at}`}>
        <div>
          {item.url
            ? <ExternalLink url={item.url}><strong>{item.title}</strong> <ArrowUpRight size={12} aria-hidden="true" /></ExternalLink>
            : <strong>{item.title}</strong>}
          {(item.publisher || item.published_at) && <p className="muted">
            {[item.publisher, item.published_at && formatTime(item.published_at)].filter(Boolean).join(" · ")}
          </p>}
          {item.snippet && <p className="search-snippet">{item.snippet}</p>}
        </div>
      </li>)}
    </ul> : null}

    {data.fetched_at && <p className="service-footnote">获取于 {formatTime(data.fetched_at)}</p>}
  </article>;
}
