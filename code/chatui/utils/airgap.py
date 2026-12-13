# -*- coding: utf-8 -*-
"""Air gap enforced by code (2026-12-13): this process may talk to this machine only.

A Python audit hook sees every name lookup and every connection made through the socket module and raises before
anything is sent. It cannot be removed once installed. Cloud keys are dropped from the environment and library
telemetry is switched off. Not covered: programs started as sub-processes (only pdftoppm, pdftotext and tesseract are
used) and network code that bypasses the socket module (uvloop's own connector serves, it does not call out here)."""
import os
import socket
import sys

ALLOWED_NAMES = {"localhost", "host.docker.internal", "ip6-localhost", socket.gethostname()}
ALLOWED_IPS = {"127.0.0.1", "::1", "0.0.0.0", "::"}
BLOCKED = []                     # (event, target) of everything refused, for the tests and the log
_installed = False


class AirGapError(OSError):
    pass


def _env():
    for key in ("NVIDIA_API_KEY", "TAVILY_API_KEY", "LANGCHAIN_API_KEY", "LANGSMITH_API_KEY", "HTTP_PROXY",
                "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(key, None)
    os.environ.update({"GRADIO_ANALYTICS_ENABLED": "False", "ANONYMIZED_TELEMETRY": "False", "HF_HUB_OFFLINE": "1",
                       "HF_HUB_DISABLE_TELEMETRY": "1", "TRANSFORMERS_OFFLINE": "1", "LANGCHAIN_TRACING_V2": "false",
                       "LANGSMITH_TRACING": "false", "DO_NOT_TRACK": "1"})


def _refuse(event, target):
    BLOCKED.append((event, str(target)))
    print("[AirGap] BLOCKED %s -> %s" % (event, target), file=sys.__stderr__, flush=True)
    raise AirGapError("air gap: connection to %s is not allowed" % (target,))


def install():
    global _installed
    _env()
    if _installed:
        return
    for name in list(ALLOWED_NAMES):
        try:
            ALLOWED_IPS.update(i[4][0] for i in socket.getaddrinfo(name, None))
        except OSError:
            pass

    def hook(event, args):
        if event in ("socket.getaddrinfo", "socket.gethostbyname"):
            host = args[0]
            host = host.decode() if isinstance(host, bytes) else host
            if host and host not in ALLOWED_NAMES and host not in ALLOWED_IPS:
                _refuse(event, host)
        elif event in ("socket.connect", "socket.sendto", "socket.sendmsg"):
            address = args[-1]
            if isinstance(address, tuple) and address:
                host = str(address[0])
                if host.startswith("::ffff:"):
                    host = host[7:]
                if host not in ALLOWED_IPS and host not in ALLOWED_NAMES and not host.startswith("127."):
                    _refuse(event, address[0])

    sys.addaudithook(hook)
    _installed = True
    print("[AirGap] on: only this machine can be reached", file=sys.__stderr__, flush=True)


# The browser half of the air gap: the page may load things only from this app and the gateway's downloads on this
# machine. Gradio's own page asks for web fonts and a script from a public CDN; this header stops the browser fetching
# them, and any remote picture an answer or file might carry.
CSP = ("default-src 'self' data: blob: 'unsafe-inline' 'unsafe-eval'; "
       "img-src 'self' data: blob: http://127.0.0.1:8090 http://localhost:8090; "
       "connect-src 'self' data: blob:")


class _Headers:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def add(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                message["headers"] = list(message["headers"]) + [(b"content-security-policy", CSP.encode())]
            await send(message)

        await self.app(scope, receive, add)


def restrict_browser():
    """Call before the Gradio app is launched."""
    from gradio import routes
    original = routes.App.create_app

    def create_app(*args, **kwargs):
        app = original(*args, **kwargs)
        app.add_middleware(_Headers)
        return app

    routes.App.create_app = staticmethod(create_app)
