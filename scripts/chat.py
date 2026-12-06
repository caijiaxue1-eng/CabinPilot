"""Start an interactive CabinPilot terminal session."""

import logging
import os
from uuid import uuid4

from langchain_core.messages import HumanMessage

from app.agent.graph import build_agent
from app.agent.routing import current_results


def main() -> None:
    logging.basicConfig(
        level=os.getenv("CABINPILOT_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    user_id = os.getenv("CABINPILOT_USER_ID", "demo-user")
    thread_id = os.getenv("CABINPILOT_THREAD_ID", f"cabinpilot-{uuid4().hex[:8]}")
    agent = build_agent(enable_services=True)
    context = {"user_id": user_id}

    print("\nCabinPilot 已启动。输入 /new 开始新会话，输入 /reset 重置当前对话，输入 exit 退出。")
    print(f"User ID: {user_id}")
    print(f"Thread ID: {thread_id}\n")

    while True:
        user_input = input("你：").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("CabinPilot 已退出。")
            break
        if not user_input:
            continue
        if user_input == "/new":
            thread_id = f"cabinpilot-{uuid4().hex[:8]}"
            print(f"已切换到新会话：{thread_id}\n")
            continue

        result = agent.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config={"configurable": {"thread_id": thread_id}},
            context=context,
        )
        response = result["messages"][-1]
        print(f"\nCabinPilot：{response.content}\n")
        for _, message in current_results(result["messages"]):
            artifact = message.artifact
            if isinstance(artifact, dict) and artifact.get("status") == "handoff":
                print(artifact["data"]["map_url"])


if __name__ == "__main__":
    main()
