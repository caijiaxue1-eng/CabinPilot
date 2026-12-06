"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight } from "lucide-react";
import Shell from "@/components/shell";
import { cabinApi, type CabinPreference } from "@/lib/api";
import type { Mode } from "@/lib/types";

export default function MemoryPage() {
  const [memory, setMemory] = useState<CabinPreference | null>(null);
  const [userId, setUserId] = useState("");
  const [mode, setMode] = useState<Mode>("demo");
  const [connected, setConnected] = useState<boolean | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let disposed = false;

    async function load() {
      try {
        const health = await cabinApi.health();
        if (disposed) return;
        setUserId(health.user_id);
        setMode(health.mode);
        setConnected(true);
        const result = await cabinApi.memory(health.user_id);
        if (!disposed) setMemory(result.preference);
      } catch (cause) {
        if (disposed) return;
        setConnected((previous) => previous ?? false);
        setError(cause instanceof Error ? cause.message : "读取偏好失败");
      } finally {
        if (!disposed) setLoading(false);
      }
    }

    void load();
    return () => { disposed = true; };
  }, []);

  return (
    <Shell mode={mode} connected={connected}>
      <div className="section-page">
        <div className="page-heading with-action">
          <h1>长期记忆</h1>
          <Link href="/demo" className="button">去对话 <ArrowRight size={15} aria-hidden="true" /></Link>
        </div>
        <section className="panel detail-panel" aria-labelledby="preferences-title">
          <div className="detail-heading">
            <h2 id="preferences-title">用户偏好</h2>
            {userId && <span className="user-id">{userId}</span>}
          </div>
          {loading ? (
            <p className="detail-message" role="status">正在读取偏好…</p>
          ) : error ? (
            <p className="detail-message error-text" role="alert">读取偏好失败：{error}</p>
          ) : memory ? (
            <>
              <dl className="preference-values">
                <div><dt>空调温度</dt><dd>{memory.temperature_c == null ? "未设置" : `${memory.temperature_c} °C`}</dd></div>
                <div><dt>风量</dt><dd>{memory.fan_speed == null ? "未设置" : `${memory.fan_speed} 档`}</dd></div>
                <div><dt>空气循环</dt><dd>{memory.circulation_mode === "inner" ? "内循环" : memory.circulation_mode === "outer" ? "外循环" : "未设置"}</dd></div>
              </dl>
              {(memory.source || memory.evidence) && (
                <dl className="preference-details">
                  {memory.source && <div><dt>来源</dt><dd>{memory.source}</dd></div>}
                  {memory.evidence && <div><dt>原始指令</dt><dd>{memory.evidence}</dd></div>}
                </dl>
              )}
            </>
          ) : (
            <div className="detail-message">
              <p>还没有保存的偏好。</p>
              <p className="muted">在对话中输入「记住我喜欢空调 24 度」即可保存。</p>
            </div>
          )}
        </section>
        {connected && !error && mode === "demo" && (
          <p className="section-note">演示模式下，偏好仅在本次后端运行期间保存。</p>
        )}
      </div>
    </Shell>
  );
}
