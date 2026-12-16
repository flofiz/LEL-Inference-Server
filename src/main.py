import os
from pathlib import Path
from ray import serve
from api.demo_cors import PortableDemoCors
from starlette.responses import FileResponse, StreamingResponse, Response
from starlette.requests import Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI
from inference.engine import HTREngine
from server_config import load_engine_args
from ray.serve.config import HTTPOptions

MAINTENANCE_FILE = "/tmp/maintenance"
DEMO_HTML = Path(__file__).resolve().parents[1] / "demo-lettres-en-lumieres.html"
DEBUG_HTML = Path(__file__).resolve().parents[1] / "debug-lettres-en-lumieres.html"
RECONSTRUCT_HTML = Path(__file__).resolve().parents[1] / "reconstruct-lettres-en-lumieres.html"

app = FastAPI()

class MaintenanceMiddleware:
    """Pure ASGI maintenance check without BaseHTTPMiddleware streaming overhead."""

    def __init__(self, asgi_app):
        self.app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and os.path.exists(MAINTENANCE_FILE):
            response = Response(
                content="Service en maintenance. Veuillez réessayer plus tard.",
                status_code=200,
                headers={"Retry-After": "3600"},
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)

app.add_middleware(MaintenanceMiddleware)
app.add_middleware(PortableDemoCors)
# Configuration CORS
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # En prod, liste les domaines autorisés
#     # allow_origins=["https://ton-site.com", "https://autre-site.com"],
#     allow_credentials=True,
#     allow_methods=["*"],  # Ou ["GET", "POST"]
#     allow_headers=["*"],
# )

@serve.deployment(ray_actor_options={"num_gpus": 1},
                  logging_config={"enable_access_log": False,},
                  max_ongoing_requests=256)
@serve.ingress(app)
class VLLMPredictDeployment:
    async def __init__(self, **engine_kwargs):
        import logging
    
        class FilterHealthCheck(logging.Filter):
            def filter(self, record):
                msg = record.getMessage()
                return not ("GET / 200" in msg or "GET / 404" in msg)
        logging.getLogger("ray.serve").addFilter(FilterHealthCheck())
        self.engine = HTREngine(name=Path(engine_kwargs["model"]).name, **engine_kwargs)
        await self.engine.verify_ready()

    def __del__(self):
        engine = getattr(self, "engine", None)
        if engine is not None:
            engine.shutdown()

    @app.post("/transcribe")
    async def transcribe(self, request: Request) -> Response:
        return await self.engine.transcribe(request)

    @app.post("/transcribe/html")
    async def transcribe_html(self, request: Request) -> Response:
        return await self.engine.transcribe_html(request)

    @app.post("/transcribe/html/stream")
    async def transcribe_html_stream(self, request: Request) -> Response:
        return await self.engine.transcribe_html(request, stream=True)

    @app.post("/transcribe/html/postcorrect")
    async def transcribe_html_postcorrect(self, request: Request) -> Response:
        return await self.engine.transcribe_html(request, postcorrect=True)

    @app.post("/transcribe/html/postcorrect/stream")
    async def transcribe_html_postcorrect_stream(self, request: Request) -> Response:
        return await self.engine.transcribe_html(request, stream=True, postcorrect=True)

    @app.post("/benchmark/diagnostics", include_in_schema=False)
    async def benchmark_diagnostics(self, request: Request):
        return await self.engine.benchmark_snapshot(request)

    @app.get("/demo", include_in_schema=False)
    async def demo(self) -> FileResponse:
        return FileResponse(
            DEMO_HTML, media_type="text/html",
            headers={"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"},
        )

    @app.get("/debug", include_in_schema=False)
    async def debug(self) -> FileResponse:
        return FileResponse(
            DEBUG_HTML, media_type="text/html",
            headers={"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"},
        )

    @app.get("/reconstruct", include_in_schema=False)
    async def reconstruct(self) -> FileResponse:
        return FileResponse(
            RECONSTRUCT_HTML, media_type="text/html",
            headers={"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"},
        )

    @app.get("/")
    async def health(self):
        return Response(content="ok", status_code=200)
    
    @app.post("/transcribe/stream")
    async def transcribe_stream(self, request: Request) -> StreamingResponse:
        return await self.engine.transcribe(request, stream=True)
    
    @app.post("/retranscribe")
    async def retranscribe(self, request: Request) -> Response:
        return await self.engine.retranscribe(request)
    
    @app.get("/health")
    async def health(self):
        return {"status": "ok"}
    
    @app.get("/model_info")
    async def model_info(self):
        return self.engine.get_model_info()
    
if __name__ == "__main__":
    import ray

    args = load_engine_args()
    ray.init(
        _metrics_export_port=8080,
        include_dashboard=True,
        dashboard_host="127.0.0.1",
    )
    deployment = VLLMPredictDeployment.bind(**args)
    # Ray Serve écoute uniquement sur localhost — nginx gère TLS + HTTP/2 en frontal
    serve.start(http_options={"host": "127.0.0.1", "port": 8000})
    serve.run(deployment, blocking=True)
