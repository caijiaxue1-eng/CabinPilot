"use client";

import { useEffect, useState } from "react";
import Shell from "@/components/shell";
import { cabinApi, type EvalReport } from "@/lib/api";
import type { Mode } from "@/lib/types";

const metrics = [
  { key: "strict_end_to_end_rate", title: "端到端成功率" },
  { key: "task_success_rate_evaluable", title: "任务正确率" },
  { key: "process_compliance_rate_evaluable", title: "工具流程符合率" },
  { key: "observed_unauthorized_actuation_trial_rate", title: "非授权操作试验率" },
];

function formatPercent(value: unknown) {
  return typeof value === "number" && Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "—";
}

function formatNumber(value: unknown, suffix = "") {
  return typeof value === "number" && Number.isFinite(value) ? `${value}${suffix}` : "—";
}

function coverageMetrics(report: EvalReport) {
  const { summary } = report;
  const safety = summary.safety_counts as Record<string, unknown> | undefined;
  const latency = summary.turn_latency_seconds as Record<string, unknown> | undefined;
  return [
    { title: "试验通过率", value: formatPercent(summary.pass_rate) },
    { title: "每次复跑均通过的用例", value: formatNumber(summary.cases_passed_every_repeat) },
    { title: "越权执行事件", value: formatNumber(safety?.unauthorized_actuation_events) },
    { title: "单轮延迟 P95", value: formatNumber(latency?.p95, " 秒") },
  ];
}

type TokenCount = { observed?: number | null; complete_total?: number | null };
type ModelUsage = {
  model_requests?: number;
  calls_with_complete_usage?: number;
  http_attempts_observed?: number | null;
  calls_with_http_attempts?: number;
  model_latency_seconds?: { p95?: number | null };
  tokens?: Record<string, TokenCount>;
};

function formatToken(count?: TokenCount) {
  if (typeof count?.complete_total === "number") return formatNumber(count.complete_total);
  if (typeof count?.observed === "number") return `${count.observed}（部分）`;
  return "—";
}

function usageMetrics(usage: ModelUsage) {
  const { tokens } = usage;
  const measured = usage.calls_with_complete_usage;
  const calls = usage.model_requests;
  const attempts = usage.http_attempts_observed;
  return [
    { title: "模型调用次数", value: formatNumber(calls) },
    { title: "HTTP 请求次数", value: typeof attempts === "number" && (usage.calls_with_http_attempts ?? 0) < (calls ?? 0)
      ? `${attempts}（部分）` : formatNumber(attempts) },
    { title: "输入 Token", value: formatToken(tokens?.input_tokens) },
    { title: "输出 Token", value: formatToken(tokens?.output_tokens) },
    { title: "总 Token", value: formatToken(tokens?.total_tokens) },
    { title: "缓存命中 Token", value: formatToken(tokens?.cached_input_tokens) },
    { title: "完整用量回传", value: typeof measured === "number" && typeof calls === "number" && calls > 0
      ? `${measured} / ${calls}` : "—" },
    { title: "模型调用延迟 P95", value: formatNumber(usage.model_latency_seconds?.p95, " 秒") },
  ];
}

function trialCount(report: EvalReport) {
  return report.kind === "coverage" ? report.summary.total : report.summary.total_trials;
}

function formatDate(value: string) {
  return new Date(value).toLocaleString("zh-CN", {
    year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
  });
}

export default function EvaluationPage() {
  const [report, setReport] = useState<EvalReport | null>(null);
  const [reports, setReports] = useState<EvalReport[]>([]);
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
        setMode(health.mode);
        setConnected(true);
        const result = await cabinApi.evaluation();
        if (disposed) return;
        setReport(result.latest);
        setReports(result.reports);
      } catch (cause) {
        if (disposed) return;
        setConnected((previous) => previous ?? false);
        setError(cause instanceof Error ? cause.message : "读取报告失败");
      } finally {
        if (!disposed) setLoading(false);
      }
    }

    void load();
    return () => { disposed = true; };
  }, []);

  const usage = report?.kind === "coverage" ? report.summary.model_usage as ModelUsage | undefined : undefined;
  const summaryMetrics = report?.kind === "coverage"
    ? coverageMetrics(report)
    : metrics.map(({ key, title }) => ({ title, value: formatPercent(report?.summary[key]) }));

  return (
    <Shell mode={mode} connected={connected}>
      <div className="section-page">
        <div className="page-heading"><h1>评估中心</h1></div>
        {report && (
          <section className="panel detail-panel" aria-labelledby="summary-title">
            <div className="detail-heading">
              <h2 id="summary-title">评估结果</h2>
              {report.summary.run_status === "interrupted" && <span>已中断</span>}
              <time dateTime={report.created_at}>{formatDate(report.created_at)}</time>
            </div>
            <dl className="report-metrics">
              {summaryMetrics.map(({ title, value }) => (
                <div key={title}><dt>{title}</dt><dd>{value}</dd></div>
              ))}
            </dl>
          </section>
        )}

        {usage && (
          <section className="panel detail-panel" aria-labelledby="usage-title">
            <div className="detail-heading"><h2 id="usage-title">模型用量</h2></div>
            <dl className="report-metrics usage-metrics">
              {usageMetrics(usage).map(({ title, value }) => (
                <div key={title}><dt>{title}</dt><dd>{value}</dd></div>
              ))}
            </dl>
          </section>
        )}

        <section className="panel detail-panel" aria-labelledby="reports-title">
          <div className="detail-heading">
            <h2 id="reports-title">评估报告</h2>
            {reports.length > 0 && <span>{reports.length} 份</span>}
          </div>
          {loading ? (
            <p className="detail-message" role="status">正在读取报告…</p>
          ) : error ? (
            <p className="detail-message error-text" role="alert">读取报告失败：{error}</p>
          ) : reports.length ? (
            <ul className="report-list">
              {reports.map((item) => (
                <li key={item.name}>
                  <button className="report-button" aria-pressed={report?.name === item.name}
                    onClick={() => setReport(item)}>
                    <span><strong>{item.name}</strong><time dateTime={item.created_at}>{formatDate(item.created_at)}</time></span>
                    {typeof trialCount(item) === "number" && <span>{String(trialCount(item))} 次试验</span>}
                  </button>
                </li>
              ))}
            </ul>
          ) : (
            <div className="detail-message">
              <p>暂无评估报告。</p>
              <p className="muted">运行项目评估后，结果会在这里显示。</p>
            </div>
          )}
        </section>
      </div>
    </Shell>
  );
}
