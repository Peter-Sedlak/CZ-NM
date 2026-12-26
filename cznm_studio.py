#!/usr/bin/env python3
"""
CZ-NM Studio — Interactive Domain Designer, Global Mesh Configurator & Storage Manager.

Launches a local web UI (http://127.0.0.1:5058) for:
  - Tab 1: Regional / LES / Historic Map Designer (any location on Earth, 5-tier scale-aware physics)
  - Tab 2: Global Cubed-Sphere Designer (C96..C384, coupled 3D ocean, auto asset builder)
  - Tab 3: Storage Paths & GPU Benchmarks (configure cznm_paths.json + RTX 4070 SUPER reference)
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT_DIR = Path(__file__).resolve().parent
REGIONAL_DIR = ROOT_DIR / "Regional"
HTML_PATH = ROOT_DIR / "cznm_studio.html"
JOBS_DIR = ROOT_DIR / "custom_jobs"
PATHS_JSON = ROOT_DIR / "cznm_paths.json"
IS_WINDOWS = sys.platform == "win32"

if str(REGIONAL_DIR) not in sys.path:
    sys.path.insert(0, str(REGIONAL_DIR))
from src.gpu_backend import detect_gpu_info as _detect_gpu_info
from src.platform_paths import default_lbc_root, default_output_root, default_static_cache_root


def _free_gib(p: Path) -> float:
    cur = p
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    try:
        return round(shutil.disk_usage(cur).free / (1024**3), 1)
    except Exception:
        return -1.0


def _scan_parent_ncs() -> list[dict]:
    out_root = default_output_root()
    found = []
    for sub in ("LES", "Historic", "Regional", ""):
        d = (out_root / sub) if sub else out_root
        if not d.exists():
            continue
        for p in d.glob("*.nc"):
            try:
                st = p.stat()
                found.append({
                    "path": str(p),
                    "label": f"[{sub or 'Root'}] {p.name} ({st.st_size / (1024**3):.1f} GB)",
                    "mtime": st.st_mtime,
                })
            except OSError:
                pass
    found.sort(key=lambda x: x["mtime"], reverse=True)
    return found[:40]


def _get_paths_status() -> dict:
    out_r = default_output_root()
    lbc_r = default_lbc_root()
    st_r = default_static_cache_root()
    return {
        "output_root": str(out_r),
        "output_free_gb": _free_gib(out_r),
        "lbc_root": str(lbc_r),
        "lbc_free_gb": _free_gib(lbc_r),
        "static_cache_root": str(st_r),
        "static_free_gb": _free_gib(st_r),
        "config_file": str(PATHS_JSON),
        "config_exists": PATHS_JSON.is_file(),
    }


_MAX_POST_BYTES = 256 * 1024  # 256 KiB payload cap
_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


class StudioHandler(BaseHTTPRequestHandler):
    session_token: str = ""
    allowed_hosts: frozenset[str] = frozenset()
    allowed_origins: frozenset[str] = frozenset()

    def log_message(self, fmt, *args):
        return

    def _add_security_headers(self, no_store: bool = True):
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if no_store:
            self.send_header("Cache-Control", "no-store")

    def _send_json(self, code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._add_security_headers(no_store=True)
        self.end_headers()
        self.wfile.write(body)

    def _is_host_allowed(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        return bool(host) and (host in self.allowed_hosts)

    def _is_same_origin(self) -> bool:
        sec_fetch = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch and sec_fetch not in ("same-origin", "none"):
            return False
        origin = (self.headers.get("Origin") or "").strip().lower()
        if origin and origin not in self.allowed_origins:
            return False
        return True

    def _verify_mutation_request(self) -> tuple[bool, int, str]:
        if not self._is_host_allowed():
            return False, 403, "Forbidden: invalid Host header"
        if not self._is_same_origin():
            return False, 403, "Forbidden: cross-origin request blocked"
        origin = (self.headers.get("Origin") or "").strip().lower()
        sec_fetch = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if origin == "null" or (sec_fetch and sec_fetch != "same-origin"):
            return False, 403, "Forbidden: cross-origin request blocked"
        ct = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ct != "application/json":
            return False, 415, "Unsupported Media Type: expected application/json"
        token = (self.headers.get("X-CZNM-Token") or "").strip()
        if not self.session_token or not hmac.compare_digest(token, self.session_token):
            return False, 403, "Forbidden: missing or invalid session token (reload CZ-NM Studio)"
        return True, 200, ""

    def do_OPTIONS(self):
        # Never grant CORS preflight permissions to any external origin
        self._send_json(403, {"ok": False, "error": "CORS preflight disabled"})

    def do_GET(self):
        if not self._is_host_allowed():
            self._send_json(403, {"ok": False, "error": "Forbidden: invalid Host header"})
            return
        req_path = urlsplit(self.path).path
        if req_path in ("/", "/index.html", "/cznm_studio.html"):
            if not HTML_PATH.exists():
                self.send_error(404, "cznm_studio.html not found")
                return
            html = HTML_PATH.read_text(encoding="utf-8")
            meta_tag = f'<meta name="cznm-token" content="{self.session_token}">'
            if "</head>" in html:
                html = html.replace("</head>", f"{meta_tag}\n</head>", 1)
            else:
                html = f"{meta_tag}\n{html}"
            data = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self._add_security_headers(no_store=True)
            self.end_headers()
            self.wfile.write(data)
            return
        if req_path == "/api/info":
            if not self._is_same_origin():
                self._send_json(403, {"ok": False, "error": "Forbidden: cross-origin request blocked"})
                return
            now = datetime.now(timezone.utc)
            def_cyc = "12" if (now.hour > 15 or (now.hour == 15 and now.minute >= 30)) else "00"
            prebuilt = [
                int(p.stem.replace("surface_c", ""))
                for p in sorted((ROOT_DIR / "Global" / "output").glob("surface_c*.npz"))
                if p.stem.replace("surface_c", "").isdigit()
            ]
            self._send_json(200, {
                "server": True,
                "is_windows": IS_WINDOWS,
                "root": str(ROOT_DIR),
                "utc_date": now.strftime("%Y%m%d"),
                "default_cycle": def_cyc,
                "gpu": _detect_gpu_info(),
                "prebuilt_global": prebuilt,
                "parent_ncs": _scan_parent_ncs(),
                "paths": _get_paths_status(),
            })
            return
        self.send_error(404)

    def do_POST(self):
        req_path = urlsplit(self.path).path
        if req_path not in ("/api/paths", "/api/launch"):
            self.send_error(404)
            return

        ok, err_code, err_msg = self._verify_mutation_request()
        if not ok:
            # Drain tiny unread body so Windows Winsock delivers the 4xx JSON instead of TCP RST
            try:
                cl = int(self.headers.get("Content-Length", "0"))
                if 0 < cl <= 8192:
                    self.rfile.read(cl)
            except ValueError:
                pass
            self.close_connection = True
            self._send_json(err_code, {"ok": False, "error": err_msg})
            return

        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"ok": False, "error": "Invalid Content-Length"})
            return
        if n <= 0:
            self._send_json(400, {"ok": False, "error": "Empty request body"})
            return
        if n > _MAX_POST_BYTES:
            self._send_json(413, {"ok": False, "error": "Request body too large"})
            return
        raw = self.rfile.read(n).decode("utf-8", errors="replace")

        if req_path == "/api/paths":
            try:
                req = json.loads(raw)
                if not isinstance(req, dict):
                    self._send_json(400, {"ok": False, "error": "JSON object expected"})
                    return
                cfg = {}
                for k in ("output_root", "lbc_root", "static_cache_root"):
                    v = str(req.get(k, "")).strip()
                    if v:
                        p = Path(v).expanduser()
                        p.mkdir(parents=True, exist_ok=True)
                        cfg[k] = str(p)
                PATHS_JSON.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
                self._send_json(200, {"ok": True, "paths": _get_paths_status()})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
            return

        try:
            req = json.loads(raw)
            if not isinstance(req, dict):
                self._send_json(400, {"ok": False, "error": "JSON object expected"})
                return
            script_text = str(req.get("script_text", "")).strip()
            job_name = "".join(c if (c.isalnum() or c in "_-") else "_" for c in str(req.get("job_name", "cznm_job")))[:56].strip("_") or "cznm_job"
            if job_name.upper() in _WINDOWS_RESERVED:
                job_name = f"job_{job_name}"
            run_now = bool(req.get("run_now", True))
            if not script_text:
                self._send_json(400, {"ok": False, "error": "Empty script"})
                return
            JOBS_DIR.mkdir(parents=True, exist_ok=True)
            ext = ".txt" if IS_WINDOWS else ".sh"
            jobs_root = JOBS_DIR.resolve()
            job_path = (jobs_root / f"run_{job_name}{ext}").resolve()
            if job_path.parent != jobs_root:
                self._send_json(400, {"ok": False, "error": "Invalid job name"})
                return
            job_path.write_text(script_text.replace("\n", "\r\n") if IS_WINDOWS else (script_text + "\n"), encoding="utf-8")
            if not IS_WINDOWS:
                os.chmod(job_path, 0o755)
            if run_now:
                env = os.environ.copy()
                cmd_lines = []
                for raw_line in script_text.splitlines():
                    ln = raw_line.strip()
                    if not ln or ln.startswith(("#", "@echo", "set -euo", "pause")):
                        continue
                    if ln.startswith("set ") and "=" in ln:
                        kv = ln[4:].strip().strip('"')
                        k, v = kv.split("=", 1)
                        env[k.strip()] = v.strip().strip('"')
                        continue
                    if ln.startswith("export ") and "=" in ln:
                        kv = ln[7:].strip()
                        k, v = kv.split("=", 1)
                        env[k.strip()] = v.strip().strip('"')
                        continue
                    cmd_lines.append(ln)
                if len(cmd_lines) == 1 and cmd_lines[0].lower().startswith("python "):
                    argv = shlex.split(cmd_lines[0], posix=not IS_WINDOWS)
                    argv[0] = sys.executable
                    subprocess.Popen(argv, cwd=str(ROOT_DIR), env=env)
                elif not IS_WINDOWS:
                    subprocess.Popen(["bash", str(job_path)], cwd=str(ROOT_DIR), env=env)
                else:
                    # Multi-step jobs: run directly via saved command without spawning cmd.exe /k .bat
                    self._send_json(200, {"ok": True, "saved": str(job_path), "launched": False, "note": "Multi-step command saved; copy and run in your terminal."})
                    return
            self._send_json(200, {"ok": True, "saved": str(job_path), "launched": run_now})
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": str(exc)})


def _build_allowed_hosts_origins(host: str, port: int) -> tuple[frozenset[str], frozenset[str]]:
    host_l = host.strip().lower()
    names = {"127.0.0.1", "localhost", "[::1]"}
    if host_l not in ("127.0.0.1", "localhost", "::1", "[::1]", "0.0.0.0", "::", ""):
        names.add(host_l)
    hosts = frozenset(f"{h}:{port}" for h in names)
    if port == 80:
        hosts = hosts | frozenset(names)
    origins = frozenset(f"http://{h}" for h in hosts)
    return hosts, origins


def main():
    p = argparse.ArgumentParser(description="CZ-NM Studio — Interactive Domain & Mesh Designer")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5058)
    p.add_argument("--no_browser", action="store_true")
    args = p.parse_args()

    url = f"http://{args.host}:{args.port}/"
    StudioHandler.session_token = secrets.token_urlsafe(32)
    StudioHandler.allowed_hosts, StudioHandler.allowed_origins = _build_allowed_hosts_origins(args.host, args.port)

    gpu = _detect_gpu_info()
    paths = _get_paths_status()
    print("=" * 78)
    print(f" CZ-NM STUDIO  ->  {url}")
    print(f" GPU     : {gpu['name']} [{gpu.get('backend', 'GPU')}{' ' + gpu['arch'] if gpu.get('arch') else ''}] | {gpu['used_gib']}/{gpu['total_gib']} GiB used ({gpu['free_gib']} GiB free)")
    print(f" Outputs : {paths['output_root']} ({paths['output_free_gb']} GB free)")
    print(f" LBCs    : {paths['lbc_root']} ({paths['lbc_free_gb']} GB free)")
    print(f" Statics : {paths['static_cache_root']} ({paths['static_free_gb']} GB free)")
    print(" Security: Same-origin + Host allowlist + per-session CSRF token enabled")
    if args.host.strip().lower() not in ("127.0.0.1", "localhost", "::1", "[::1]"):
        print(f" WARNING : Binding to non-loopback host '{args.host}' exposes Studio controls on your network!")
    print(" Keep this window open while using Studio (Ctrl+C to stop).")
    print("=" * 78, flush=True)

    srv = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    if not args.no_browser and (IS_WINDOWS or os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nCZ-NM Studio stopped.")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
