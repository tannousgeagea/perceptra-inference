"""Who may use the service, and where it will download a model from."""

import io
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from perceptra_inference.config import InferenceConfig
from perceptra_inference.exceptions import ModelLoadError
from perceptra_inference.model_registry import ModelRegistry
from service.main import create_app

SECRET = b"internal-only: not for the caller"


class _Backend:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def load(self) -> None:
        pass

    def close(self) -> None:
        pass

    def predict(self, image, confidence_threshold, max_detections):
        return []


class _Origin:
    """A web server on loopback: stands for something inside the network."""

    def __init__(self) -> None:
        origin = self
        self.hits: list[str] = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                origin.hits.append(self.path)
                if self.path.startswith("/redirect"):
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{origin.port}/model.onnx")
                    self.end_headers()
                    return
                if self.path.startswith("/denied"):
                    self.send_response(403)
                    self.end_headers()
                    self.wfile.write(SECRET)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(SECRET)))
                self.end_headers()
                self.wfile.write(SECRET)

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def url(self, path: str = "/model.onnx") -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def origin():
    server = _Origin()
    yield server
    server.close()


@pytest.fixture(autouse=True)
def fake_backend(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ModelRegistry, "_build_backend", lambda self, data, task, names: _Backend(data))


def _config(**server) -> InferenceConfig:
    cfg = InferenceConfig()
    cfg.runtime.device = "cpu"
    for name, value in server.items():
        setattr(cfg.server, name, value)
    return cfg


def _jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(buffer, format="JPEG")
    return buffer.getvalue()


AUTH = {"Authorization": "Bearer key-one"}


# ── keys ────────────────────────────────────────────────────────────────────


def test_without_api_keys_every_route_but_health_refuses(origin: _Origin) -> None:
    with TestClient(create_app(_config())) as c:
        assert c.get("/v1/healthz").status_code == 200
        assert c.post("/v1/models/load", json={"version_id": "v", "storage_url": origin.url()}).status_code == 503
        assert c.delete("/v1/models/v").status_code == 503
        assert c.post("/v1/infer/v", files={"file": ("a.jpg", _jpeg(), "image/jpeg")}).status_code == 503
    assert origin.hits == []


def test_every_route_wants_the_key(origin: _Origin) -> None:
    with TestClient(create_app(_config(api_keys=["key-one"]))) as c:
        body = {"version_id": "v", "storage_url": origin.url()}
        upload = {"file": ("a.jpg", _jpeg(), "image/jpeg")}
        assert c.post("/v1/models/load", json=body).status_code == 401
        assert c.post("/v1/infer/v", files=upload).status_code == 401, "inference used to be open to anyone"
        assert c.delete("/v1/models/v").status_code == 401
        for wrong in ("key", "key-one ", "k", ""):
            assert c.post("/v1/infer/v", files=upload, headers={"Authorization": f"Bearer {wrong}"}).status_code in (401, 403)
        assert c.post("/v1/infer/v", files=upload, headers=AUTH).status_code == 404  # authenticated; no such model
    assert origin.hits == []


def test_keys_from_the_environment_are_whole_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """INFERENCE_SERVER_API_KEYS used to be kept as one string, which any fragment of a key matched."""
    monkeypatch.setenv("INFERENCE_SERVER_API_KEYS", "alpha-key, beta-key")
    monkeypatch.setenv("INFERENCE_RUNTIME_DEVICE", "cpu")
    monkeypatch.setenv("INFERENCE_CONFIG_PATH", "/nonexistent.yaml")
    app = create_app()
    assert app.state.config.server.api_keys == ["alpha-key", "beta-key"]
    upload = {"file": ("a.jpg", _jpeg(), "image/jpeg")}
    with TestClient(app) as c:
        for fragment in ("a", "alpha", "key", "alpha-key, beta-key", ","):
            response = c.post("/v1/infer/v", files=upload, headers={"Authorization": f"Bearer {fragment}"})
            assert response.status_code == 403, fragment
        assert c.post("/v1/infer/v", files=upload, headers={"Authorization": "Bearer beta-key"}).status_code == 404


def test_anonymous_use_is_an_explicit_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_SERVER_ALLOW_ANONYMOUS", "true")
    monkeypatch.setenv("INFERENCE_RUNTIME_DEVICE", "cpu")
    monkeypatch.setenv("INFERENCE_CONFIG_PATH", "/nonexistent.yaml")
    with TestClient(create_app()) as c:
        assert c.post("/v1/infer/v", files={"file": ("a.jpg", _jpeg(), "image/jpeg")}).status_code == 404


# ── where a model may come from ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:{port}/model.onnx", "http://localhost:{port}/model.onnx",
        "http://169.254.169.254/latest/meta-data/iam/security-credentials/",
        "http://[::ffff:169.254.169.254]/", "http://10.0.0.5/model.onnx", "http://2130706433:{port}/",
        "file:///etc/passwd", "gopher://127.0.0.1:6379/_FLUSHALL", "http://user:pw@127.0.0.1:{port}/",
    ],
)
def test_internal_addresses_are_refused(origin: _Origin, url: str) -> None:
    with TestClient(create_app(_config(api_keys=["key-one"]))) as c:
        response = c.post("/v1/models/load", json={"version_id": "v", "storage_url": url.format(port=origin.port)}, headers=AUTH)
        assert response.status_code == 422, response.text
        assert "refused" in response.json()["detail"]
        assert c.get("/v1/healthz").json()["loaded_models"] == []
    assert origin.hits == []


def test_the_answer_says_nothing_about_the_other_end(origin: _Origin) -> None:
    """Neither the address (it carries a signature) nor what the server said comes back."""
    cfg = _config(api_keys=["key-one"], model_url_allowed_hosts=[f"127.0.0.1:{origin.port}"])
    with TestClient(create_app(cfg)) as c:
        for path in ("/denied?X-Amz-Signature=abcdef", "/redirect"):
            response = c.post("/v1/models/load", json={"version_id": "v", "storage_url": origin.url(path)}, headers=AUTH)
            assert response.status_code == 422
            text = response.text
            assert SECRET.decode() not in text and "abcdef" not in text and str(origin.port) not in text, text
    assert origin.hits == ["/denied?X-Amz-Signature=abcdef", "/redirect"], "the redirect was not followed"


def test_an_internal_store_the_operator_named(origin: _Origin) -> None:
    cfg = _config(api_keys=["key-one"], model_url_allowed_hosts=[f"127.0.0.1:{origin.port}"])
    with TestClient(create_app(cfg)) as c:
        response = c.post("/v1/models/load", json={"version_id": "v", "storage_url": origin.url()}, headers=AUTH)
        assert response.status_code == 201, response.text
        assert c.get("/v1/healthz").json()["loaded_models"] == ["v"]


def test_size_limit(origin: _Origin) -> None:
    registry = ModelRegistry(allowed_hosts=[f"127.0.0.1:{origin.port}"], max_model_bytes=8)
    with pytest.raises(ModelLoadError):
        registry.load_model("v", origin.url())
    assert registry.loaded_version_ids() == []


def test_operator_preload_may_name_an_internal_host(origin: _Origin) -> None:
    registry = ModelRegistry()
    with pytest.raises(ModelLoadError):
        registry.load_model("v", origin.url())
    registry.load_model("v", origin.url(), trusted=True)
    assert registry.loaded_version_ids() == ["v"]
    with pytest.raises(ModelLoadError):  # still no redirects
        registry.load_model("w", origin.url("/redirect"), trusted=True)
