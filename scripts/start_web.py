"""Start the local CabinPilot API and Next.js dashboard together."""

import argparse
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener
import webbrowser


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
VENV = ROOT / ".venv"
VENV_PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
HOST = "127.0.0.1"
API_PORT = 8000
WEB_PORT = 3000
API_URL = f"http://{HOST}:{API_PORT}"
WEB_URL = f"http://{HOST}:{WEB_PORT}"
WEB_IMPORTS = "import fastapi, uvicorn, dotenv; from pydantic import StringConstraints"
REAL_IMPORTS = "import app.agent.graph; from langgraph.store.sqlite import SqliteStore"


def backend_python(imports, requirements):
    for candidate in (Path(sys.executable), VENV_PYTHON):
        if candidate.is_file() and subprocess.run(
            [candidate, "-c", imports], cwd=ROOT, capture_output=True,
        ).returncode == 0:
            return candidate

    if not VENV_PYTHON.is_file():
        print("Creating a local Python environment...", flush=True)
        subprocess.run([sys.executable, "-m", "venv", VENV], cwd=ROOT, check=True)
    print("Installing Python dependencies for CabinPilot...", flush=True)
    command = [VENV_PYTHON, "-m", "pip", "install"]
    for requirement in requirements:
        command.extend(["-r", requirement])
    subprocess.run(command, cwd=ROOT, check=True)
    subprocess.run([VENV_PYTHON, "-c", imports], cwd=ROOT, check=True)
    return VENV_PYTHON


def frontend_command():
    node = shutil.which("node")
    if not node:
        raise RuntimeError("Install Node.js 20.9 or later with npm, then reopen the launcher.")
    version = subprocess.check_output([node, "--version"], text=True).strip().lstrip("v")
    major, minor = map(int, version.split(".")[:2])
    if (major, minor) < (20, 9):
        raise RuntimeError(f"Node.js {version} is installed. This project requires Node.js 20.9 or later.")

    modules = WEB / "node_modules"
    next_cli = modules / "next" / "dist" / "bin" / "next"
    if not next_cli.is_file() or not (modules / ".package-lock.json").is_file():
        npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
        if not npm:
            raise RuntimeError("npm was not found. Install Node.js with npm and reopen the launcher.")
        print("Installing frontend dependencies (first launch may take a few minutes)...", flush=True)
        subprocess.run([npm, "ci", "--no-audit", "--no-fund"], cwd=WEB, check=True)
    return [node, next_cli, "dev", "--hostname", HOST, "--port", str(WEB_PORT)]


def check_ports():
    for port in (API_PORT, WEB_PORT):
        try:
            connection = socket.create_connection((HOST, port), timeout=0.5)
        except OSError:
            continue
        connection.close()
        raise RuntimeError(f"Port {port} is already in use. Close the existing server and run the launcher again.")


def wait_for_http(process, url, label, timeout):
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        code = process.poll()
        if code is not None:
            raise RuntimeError(f"{label} exited with code {code}. See the output above.")
        try:
            with opener.open(url, timeout=3) as response:
                if response.status == 200:
                    return
        except (URLError, OSError):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"{label} did not become ready at {url}. See the output above.")


def stop_process(process):
    if os.name == "nt":
        if process.poll() is None:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            process.kill()
        else:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("demo", "real"), nargs="?")
    args = parser.parse_args()
    processes = []
    try:
        if sys.version_info < (3, 11):
            raise RuntimeError("Python 3.11 or later is required.")
        check_ports()
        front = frontend_command()
        python = backend_python(WEB_IMPORTS, ["requirements-web.txt"])
        mode = args.mode or os.environ.get("CABINPILOT_WEB_MODE")
        if not mode:
            mode = subprocess.check_output([
                python, "-c", "from dotenv import dotenv_values; "
                "print(dotenv_values('.env').get('CABINPILOT_WEB_MODE') or 'demo')",
            ], cwd=ROOT, text=True).strip()
        if mode not in {"demo", "real"}:
            raise RuntimeError("Set CABINPILOT_WEB_MODE to demo or real in .env.")
        if mode == "real":
            python = backend_python(f"{WEB_IMPORTS}; {REAL_IMPORTS}",
                                    ["requirements.txt", "requirements-web.txt"])

        print(f"Starting CabinPilot in {mode} mode...", flush=True)
        env = {**os.environ, "CABINPILOT_WEB_MODE": mode, "NEXT_PUBLIC_CABINPILOT_API": API_URL}
        group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        backend = subprocess.Popen([python, "-m", "uvicorn", "app.web_api.main:app",
                                    "--host", HOST, "--port", str(API_PORT)], cwd=ROOT, env=env, **group)
        processes.append(backend)
        wait_for_http(backend, f"{API_URL}/api/health", "CabinPilot API", 45)

        frontend = subprocess.Popen(front, cwd=WEB, env=env, **group)
        processes.append(frontend)
        wait_for_http(frontend, WEB_URL, "CabinPilot dashboard", 150)
        print(f"CabinPilot is ready at {WEB_URL}. Press Ctrl+C in this window to stop it.", flush=True)
        if not webbrowser.open(WEB_URL):
            print(f"Open {WEB_URL} in your browser.", flush=True)

        while all(process.poll() is None for process in processes):
            time.sleep(0.5)
        raise RuntimeError("A server stopped. See the output above.")
    except KeyboardInterrupt:
        print("\nStopping CabinPilot...", flush=True)
        return 0
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Startup failed: {error}", file=sys.stderr, flush=True)
        return 1
    finally:
        for process in reversed(processes):
            stop_process(process)


if __name__ == "__main__":
    raise SystemExit(main())
