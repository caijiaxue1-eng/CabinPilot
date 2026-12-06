"use client";

import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { cabinApi } from "@/lib/api";
import type { ChatMessage, TraceEvent } from "@/lib/types";

const storageKey = "cabinpilot.chat.v1";
const emptyMessages: ChatMessage[] = [];

type Session = { threadId: string; messages: ChatMessage[] };
type ChatSession = {
  ready: boolean;
  busy: boolean;
  messages: ChatMessage[];
  send: (prompt: string) => Promise<TraceEvent[] | null>;
  reset: () => void;
};

const ChatSessionContext = createContext<ChatSession | null>(null);

function newSession(): Session {
  return { threadId: `web-${crypto.randomUUID()}`, messages: [] };
}

function loadSession(): Session {
  try {
    const stored = window.sessionStorage.getItem(storageKey);
    if (stored) {
      const saved: Session | null = JSON.parse(stored);
      if (saved && /^web-[a-f0-9-]{36}$/.test(saved.threadId) && Array.isArray(saved.messages) &&
          saved.messages.every((message) => message && typeof message.id === "string" &&
            typeof message.text === "string" && typeof message.time === "string" &&
            (message.from === "user" || message.from === "assistant") &&
            (message.serviceResults === undefined || Array.isArray(message.serviceResults)))) {
        return saved;
      }
    }
  } catch {
    // A disabled or unreadable storage entry can fall back to an in-memory session.
  }
  return newSession();
}

export function ChatSessionProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<Session | null>(null);
  const [busy, setBusy] = useState(false);
  const requestInProgress = useRef(false);

  useEffect(() => {
    const restored = loadSession();
    setSession((current) => current ?? restored);
  }, []);

  useEffect(() => {
    if (!session) return;
    try {
      window.sessionStorage.setItem(storageKey, JSON.stringify(session));
    } catch {
      // Page navigation can still use the session held by the root layout.
    }
  }, [session]);

  function append(threadId: string, from: ChatMessage["from"], text: string, serviceResults?: ChatMessage["serviceResults"]) {
    const message: ChatMessage = {
      id: crypto.randomUUID(), from, text, serviceResults, time: new Date().toISOString(),
    };
    setSession((current) => current?.threadId === threadId
      ? { ...current, messages: [...current.messages, message] }
      : current);
  }

  async function send(prompt: string) {
    if (!session || requestInProgress.current) return null;
    const { threadId } = session;
    requestInProgress.current = true;
    setBusy(true);
    append(threadId, "user", prompt);
    try {
      const result = await cabinApi.chat(prompt, threadId);
      append(threadId, "assistant", result.reply, result.service_results);
      return result.trace;
    } catch (error) {
      const detail = error instanceof Error ? error.message : "请求失败";
      append(threadId, "assistant", `本轮请求失败：${detail}`);
      return null;
    } finally {
      requestInProgress.current = false;
      setBusy(false);
    }
  }

  function reset() {
    if (!requestInProgress.current) setSession(newSession());
  }

  return (
    <ChatSessionContext.Provider value={{ ready: session !== null, busy, messages: session?.messages ?? emptyMessages, send, reset }}>
      {children}
    </ChatSessionContext.Provider>
  );
}

export function useChatSession() {
  const session = useContext(ChatSessionContext);
  if (!session) throw new Error("ChatSessionProvider is required");
  return session;
}
