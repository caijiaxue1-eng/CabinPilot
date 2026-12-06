"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { CarFront } from "lucide-react";
import type { ReactNode } from "react";
import type { Mode } from "@/lib/types";

const navigation = [
  { href: "/demo", label: "座舱控制" },
  { href: "/services", label: "出行与信息" },
  { href: "/memory", label: "长期记忆" },
  { href: "/evaluation", label: "评估中心" },
];

type ShellProps = {
  children: ReactNode;
  mode: Mode;
  connected: boolean | null;
};

export default function Shell({ children, mode, connected }: ShellProps) {
  const pathname = usePathname();
  const status =
    connected === null ? "连接中" :
    !connected ? "后端未连接" :
    mode === "real" ? "Agent 模式" : "演示模式";

  return (
    <>
      <a className="skip-link" href="#main-content">跳到主要内容</a>
      <header className="site-header">
        <div className="header-inner">
          <Link href="/demo" className="brand">
            <span className="brand-icon"><CarFront size={18} aria-hidden="true" /></span>
            <span>CabinPilot</span>
          </Link>
          <nav className="navigation" aria-label="主导航">
            {navigation.map(({ href, label }) => (
              <Link key={href} href={href} aria-current={pathname === href ? "page" : undefined}>
                {label}
              </Link>
            ))}
          </nav>
          <span className="connection-status" aria-live="polite">
            <i aria-hidden="true" className={connected ? "connection-dot online" : "connection-dot"} />
            {status}
          </span>
        </div>
      </header>
      <main id="main-content" className="page">{children}</main>
    </>
  );
}
