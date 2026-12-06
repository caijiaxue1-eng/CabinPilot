"use client";

import { useEffect, useState, type FormEvent } from "react";
import { ArrowRight, CloudSun, MapPin, Navigation, Newspaper, Search } from "lucide-react";
import Shell from "@/components/shell";
import ServiceResultCard from "@/components/service-result";
import { cabinApi } from "@/lib/api";
import type { Mode, Place, ServiceArgs, ServiceName, ServiceResult } from "@/lib/types";

const services = [
  { name: "plan_route", label: "规划路线", icon: Navigation },
  { name: "search_places", label: "找地点", icon: MapPin },
  { name: "get_weather", label: "查天气", icon: CloudSun },
  { name: "get_news", label: "看新闻", icon: Newspaper },
  { name: "search_web", label: "搜网页", icon: Search },
] as const;

type Fields = { origin: string; destination: string; waypoints: string; near: string; query: string;
  category: string; location: string; topic: string; webQuery: string };
const emptyFields: Fields = { origin: "", destination: "", waypoints: "", near: "", query: "",
  category: "", location: "", topic: "", webQuery: "" };
const examples: Record<ServiceName, Partial<Fields>> = {
  plan_route: { origin: "杭州西湖", destination: "杭州东站" },
  search_places: { near: "杭州西湖", category: "cafe", query: "" },
  get_weather: { location: "北京" },
  get_news: { topic: "新能源汽车" },
  search_web: { webQuery: "北京科技大学" },
};

export default function ServicesPage() {
  const [mode, setMode] = useState<Mode>("demo");
  const [connected, setConnected] = useState<boolean | null>(null);
  const [selected, setSelected] = useState<ServiceName>("plan_route");
  const [fields, setFields] = useState<Fields>(emptyFields);
  const [result, setResult] = useState<ServiceResult | null>(null);
  const [lastArgs, setLastArgs] = useState<ServiceArgs | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    void cabinApi.health().then((health) => {
      if (active) {
        setMode(health.mode);
        setConnected(true);
      }
    }).catch(() => {
      if (active) setConnected(false);
    });
    return () => { active = false; };
  }, []);

  function change(name: keyof Fields, value: string) {
    setFields((previous) => ({ ...previous, [name]: value }));
  }

  function input(name: keyof Fields, label: string, placeholder: string, required = false) {
    return <label className="service-field">
      <span>{label}</span>
      <input value={fields[name]} onChange={(event) => change(name, event.target.value)}
        maxLength={name === "waypoints" ? 320 : 160} required={required} placeholder={placeholder} />
    </label>;
  }

  async function run(args: ServiceArgs) {
    setBusy(true);
    setResult(null);
    setError("");
    setLastArgs(args);
    try {
      const response = await cabinApi.service(selected, args);
      setConnected(true);
      setResult(response);
    } catch (error) {
      setError(error instanceof Error ? error.message : "查询失败，请稍后重试。");
    } finally {
      setBusy(false);
    }
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    const f = fields;
    let args: ServiceArgs;
    switch (selected) {
      case "plan_route": {
        const waypoints = f.waypoints.split(/[、，,]/).map((text) => text.trim()).filter(Boolean);
        if (waypoints.length > 3) {
          setResult(null);
          setError("请填写最多 3 个途经点。");
          return;
        }
        args = {origin: f.origin.trim(), destination: f.destination.trim(), waypoints};
        break;
      }
      case "search_places":
        args = { ...(f.query.trim() && {query: f.query.trim()}), ...(f.near.trim() && {near: f.near.trim()}),
          ...(f.category && {category: f.category}) };
        break;
      case "get_weather":
        args = {location: f.location.trim()};
        break;
      case "get_news":
        args = f.topic.trim() ? {topic: f.topic.trim()} : {};
        break;
      case "search_web":
        args = {query: f.webQuery.trim()};
        break;
    }
    void run(args);
  }

  function selectPlace(place: Place) {
    const field = result?.data.field;
    if (!lastArgs || !field || field === "waypoint" || !place.choice || busy) return;
    void run({...lastArgs, [`${field}_choice`]: place.choice});
  }

  const current = services.find((service) => service.name === selected)!;
  const canChoose = result?.data.field && result.data.field !== "waypoint";

  return <Shell mode={mode} connected={connected}>
    <div className="page-heading"><h1>出行与信息</h1></div>
    <div className="services-layout">
      <section className="panel service-controls" aria-label="出行与信息查询">
        <nav className="service-tabs" aria-label="查询类型">
          {services.map(({name, label, icon: Icon}) => (
            <button key={name} className="button" type="button" disabled={busy} aria-pressed={selected === name}
              onClick={() => {setSelected(name); setResult(null); setError("");}}>
              <Icon size={15} aria-hidden="true" /> {label}
            </button>
          ))}
        </nav>
        <form className="service-form" onSubmit={submit}>
          <div className="service-form-heading">
            <h2>{current.label}</h2>
            <button type="button" className="button small" disabled={busy}
              onClick={() => setFields((previous) => ({...previous, ...examples[selected]}))}>填入示例</button>
          </div>
          <fieldset disabled={busy}>
            {selected === "plan_route" && <>
              {input("origin", "出发地", "例如 杭州西湖", true)}
              {input("destination", "目的地", "例如 杭州东站", true)}
              {input("waypoints", "途经点（可选）", "最多 3 个，用顿号分隔")}
            </>}
            {selected === "search_places" && <>
              {input("query", "地点名称", "例如 北京科技大学", !fields.category)}
              {input("near", "在哪附近", "例如 杭州西湖", !!fields.category)}
              <label className="service-field">
                <span>附近类别</span>
                <select value={fields.category} onChange={(event) => change("category", event.target.value)}>
                  <option value="">按地点名称搜索</option>
                  <option value="charging_station">充电站</option>
                  <option value="parking">停车场</option>
                  <option value="cafe">咖啡店</option>
                  <option value="restaurant">餐厅</option>
                  <option value="fuel">加油站</option>
                </select>
              </label>
            </>}
            {selected === "get_weather" && input("location", "城市", "例如 北京", true)}
            {selected === "get_news" && input("topic", "主题（可选）", "例如 新能源汽车")}
            {selected === "search_web" && input("webQuery", "搜索内容", "例如 北京科技大学", true)}
          </fieldset>
          <button type="submit" className="button primary" disabled={busy || connected === null}>
            {busy ? "正在查询…" : current.label} <ArrowRight size={15} aria-hidden="true" />
          </button>
        </form>
      </section>
      <section className="panel service-results" aria-label="查询结果" aria-live="polite">
        {result ? <ServiceResultCard result={result} onSelect={canChoose ? selectPlace : undefined} />
          : <div className="service-empty">
              <current.icon size={28} strokeWidth={1.5} aria-hidden="true" />
              {error ? <p className="service-error" role="alert">{error}</p>
                : <p>{busy ? "正在获取数据…" : "查询结果会在这里显示。"}</p>}
            </div>}
      </section>
    </div>
  </Shell>;
}
