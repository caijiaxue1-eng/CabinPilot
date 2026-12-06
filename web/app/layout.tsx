import type { Metadata } from "next";
import { ChatSessionProvider } from "@/components/chat-session";
import "leaflet/dist/leaflet.css";
import "./globals.css";
export const metadata: Metadata = {
  title: "CabinPilot · 座舱控制台",
  description: "CabinPilot 智能座舱 Agent，支持模拟车控、出行查询和长期偏好。",
};
export default function RootLayout({children}:{children:React.ReactNode}) {
  return <html lang="zh-CN"><body><ChatSessionProvider>{children}</ChatSessionProvider></body></html>;
}
