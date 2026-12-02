"""Kiểm thử REST API không cần dataset hoặc model đã huấn luyện."""

from __future__ import annotations

import json
import sqlite3
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.web.config import Settings
from app.web.main import create_app

# Nhãn stub khớp với DL classifier output
_STUB_CLASS_NAMES = [
    "cam-chin", "cam-chua-chin", "cam-hong",
    "chuoi-chin", "chuoi-chua-chin", "chuoi-hong",
    "xoai-chin", "xoai-chua-chin", "xoai-hong",
]

CLASS_NAMES = tuple(_STUB_CLASS_NAMES)


class StubClassifier:
    """Thay classifier ở biên HTTP để kiểm thử độc lập artifact model."""

    is_ready = False
    supports_probability_output = True

    def __init__(self, _model_dir: Path) -> None:
        self.is_ready = False

    def load(self) -> "StubClassifier":
        self.is_ready = True
        return self

    def get_info(self) -> dict:
        return {
            "model_name": "SVM test stub",
            "n_classes": len(CLASS_NAMES),
            "class_names": list(CLASS_NAMES),
            "n_features": 51,
            "use_pca": False,
            "val_metrics": {},
            "test_metrics": {"accuracy": 0.9, "macro_f1": 0.88},
            "n_train": 10,
            "status": "Sẵn sàng",
        }

    def predict_from_bytes(self, _image_bytes: bytes) -> dict:
        probabilities = {name: 0.0 for name in CLASS_NAMES}
        probabilities["chuoi-chin"] = 0.75
        probabilities["chuoi-hong"] = 0.25
        return {
            "class_id": 3,
            "class_name": "chuoi-chin",
            "fruit": "chuoi",
            "ripeness": "chin",
            "confidence": 0.75,
            "probabilities": probabilities,
            "processing_time_ms": 4.2,
        }


def make_client(tmp_path: Path, classifier_factory=StubClassifier) -> TestClient:
    app_settings = Settings(
        model_dir=tmp_path / "models",
        history_db=tmp_path / "history.sqlite3",
        frontend_root=Path(__file__).parents[1] / "app" / "web" / "frontend",
        reports_root=tmp_path / "reports",
        max_upload_bytes=10 * 1024 * 1024,
    )
    return TestClient(create_app(app_settings, classifier_factory))


def make_png() -> bytes:
    output = BytesIO()
    Image.new("RGB", (32, 32), color=(190, 120, 55)).save(output, format="PNG")
    return output.getvalue()


def test_health_and_frontend_pages_are_served(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["data"]["status"] == "ready"
        assert health.json()["data"]["model_name"] == "SVM test stub"

        assert "Vườn chín" in client.get("/").text
        assert "Ảnh chụp trái cây" in client.get("/pages/recognition.html").text
        assert client.get("/static/css/main.css").status_code == 200
        assert client.get("/pages/not-allowed.html").status_code == 404


def test_frontend_models_are_served(tmp_path: Path) -> None:
    frontend_root = tmp_path / "frontend"
    models_root = frontend_root / "models"
    models_root.mkdir(parents=True)
    (frontend_root / "index.html").write_text("<html></html>", encoding="utf-8")
    (models_root / "config.json").write_text(json.dumps({"backbone": "test"}), encoding="utf-8")
    settings = Settings(
        model_dir=tmp_path / "model-artifacts",
        history_db=tmp_path / "history.sqlite3",
        frontend_root=frontend_root,
        reports_root=tmp_path / "reports",
        max_upload_bytes=10 * 1024 * 1024,
    )

    with TestClient(create_app(settings, StubClassifier)) as client:
        response = client.get("/models/config.json")

    assert response.status_code == 200
    assert response.json() == {"backbone": "test"}


def test_feature_importance_report_is_served(tmp_path: Path) -> None:
    reports_root = tmp_path / "reports"
    reports_root.mkdir()
    expected_image = make_png()
    (reports_root / "feature_importance.png").write_bytes(expected_image)

    with make_client(tmp_path) as client:
        response = client.get("/reports/feature_importance.png")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content == expected_image


def test_algorithm_chart_is_shown_from_the_default_report_directory(
    tmp_path: Path, monkeypatch
) -> None:
    model_dir = tmp_path / "models-whole-scene"
    model_dir.mkdir()
    expected_image = make_png()
    reports_dir = tmp_path / "reports-whole-scene"
    reports_dir.mkdir()
    (reports_dir / "model_comparison.png").write_bytes(expected_image)

    monkeypatch.setenv("FRUIT_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("FRUIT_HISTORY_DB", str(tmp_path / "history.sqlite3"))
    monkeypatch.setenv(
        "FRUIT_FRONTEND_DIR",
        str(Path(__file__).parents[1] / "app" / "web" / "frontend"),
    )
    monkeypatch.delenv("FRUIT_REPORTS_DIR", raising=False)

    settings = Settings.from_environment()
    with TestClient(create_app(settings, StubClassifier)) as client:
        page = client.get("/pages/model-info.html")
        response = client.get("/reports/model_comparison.png")

    assert settings.reports_root == reports_dir
    assert 'id="model-reports"' in page.text
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content == expected_image


def test_explicit_report_directory_overrides_default(
    tmp_path: Path, monkeypatch
) -> None:
    model_dir = tmp_path / "models-whole-scene"
    model_dir.mkdir()
    custom_reports_dir = tmp_path / "custom-reports"
    monkeypatch.setenv("FRUIT_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("FRUIT_REPORTS_DIR", str(custom_reports_dir))

    assert Settings.from_environment().reports_root == custom_reports_dir


def test_default_settings_use_folder_models_and_reports(monkeypatch) -> None:
    monkeypatch.delenv("FRUIT_MODEL_DIR", raising=False)
    monkeypatch.delenv("FRUIT_REPORTS_DIR", raising=False)

    settings = Settings.from_environment()
    assert settings.model_dir.name == "models"
    assert settings.reports_root.name == "reports"


def test_openapi_describes_api_contract(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        schema = client.get("/openapi.json").json()
        snapshot_path = Path(__file__).parents[1] / "app" / "web" / "openapi.json"
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        assert schema == snapshot
        assert {"/api/health", "/api/predict", "/api/model-info", "/api/history", "/api/statistics"} <= set(schema["paths"])
        upload = schema["paths"]["/api/predict"]["post"]["requestBody"]
        assert "multipart/form-data" in upload["content"]


def test_predict_persists_metadata_only_and_updates_statistics(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        response = client.post(
            "/api/predict",
            files={"file": ("folder\\banana.png", make_png(), "image/png")},
        )
        assert response.status_code == 200
        prediction = response.json()["data"]
        assert prediction["predicted_class"] == 3
        assert prediction["fruit_type"] == "chuoi"
        assert prediction["confidence"] == 0.75
        assert prediction["class_name_vi"] == "Chuối · Chín"
        assert "probabilities" in prediction
        assert prediction["filename"] == "banana.png"

        history = client.get("/api/history").json()["data"]
        assert history["total"] == 1
        assert history["items"][0]["class_name"] == "chuoi-chin"

        statistics = client.get("/api/statistics").json()["data"]
        assert statistics["total_predictions"] == 1
        assert statistics["unique_classes"] == 1
        assert next(row for row in statistics["by_class"] if row["class_name"] == "chuoi-chin")["count"] == 1
        assert sum(row["count"] for row in statistics["by_day"]) == 1

        with sqlite3.connect(tmp_path / "history.sqlite3") as connection:
            columns = connection.execute("PRAGMA table_info(predictions)").fetchall()
        assert "image_bytes" not in {row[1] for row in columns}


def test_upload_rejects_unsupported_invalid_and_oversized_files(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        unsupported = client.post(
            "/api/predict", files={"file": ("fruit.gif", make_png(), "image/gif")}
        )
        assert unsupported.status_code == 415
        assert unsupported.json()["error"]["code"] == "unsupported_format"

        invalid = client.post(
            "/api/predict", files={"file": ("broken.png", b"not an image", "image/png")}
        )
        assert invalid.status_code == 422
        assert invalid.json()["error"]["code"] == "invalid_image"

        oversized_settings = Settings(
            model_dir=tmp_path / "models",
            history_db=tmp_path / "small-limit.sqlite3",
            frontend_root=Path(__file__).parents[1] / "app" / "web" / "frontend",
            reports_root=tmp_path / "reports",
            max_upload_bytes=24,
        )
        oversized_client = TestClient(create_app(oversized_settings, StubClassifier))
        with oversized_client:
            oversized = oversized_client.post(
                "/api/predict", files={"file": ("large.png", make_png(), "image/png")}
            )
        assert oversized.status_code == 413
        assert oversized.json()["error"]["code"] == "file_too_large"


def test_history_filters_and_can_be_cleared(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        for filename in ("banana.png", "mango.png"):
            response = client.post(
                "/api/predict", files={"file": (filename, make_png(), "image/png")}
            )
            assert response.status_code == 200

        filtered = client.get("/api/history", params={"q": "mango", "class_name": "chuoi-chin"}).json()["data"]
        assert filtered["total"] == 1
        assert filtered["items"][0]["filename"] == "mango.png"

        deleted = client.delete("/api/history").json()["data"]["deleted"]
        assert deleted == 2
        assert client.get("/api/history").json()["data"]["total"] == 0


def test_statistics_keeps_legacy_history_labels(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        client.app.state.history_service.add(
            {
                "filename": "old-apple.png",
                "predicted_class": 0,
                "class_name": "Apple Ripe",
                "fruit_type": "Apple",
                "ripeness": "Ripe",
                "confidence": 0.8,
                "processing_time_ms": 3.0,
            }
        )

        statistics = client.get("/api/statistics").json()["data"]

    by_fruit = {row["fruit"]: row["count"] for row in statistics["by_fruit"]}
    by_class = {row["class_name"]: row["count"] for row in statistics["by_class"]}
    assert by_fruit["Apple"] == 1
    assert by_class["Apple Ripe"] == 1


def test_missing_model_leaves_api_alive_and_reports_unavailable(tmp_path: Path) -> None:
    def missing_model(_model_dir: Path):
        raise FileNotFoundError("model missing")

    with make_client(tmp_path, missing_model) as client:
        assert client.get("/api/health").json()["data"]["status"] == "degraded"
        prediction = client.post(
            "/api/predict", files={"file": ("fruit.png", make_png(), "image/png")}
        )
        assert prediction.status_code == 503
        assert prediction.json()["error"]["code"] == "model_not_ready"
        assert client.get("/api/model-info").status_code == 200


def test_unavailable_probability_api_omits_confidence_and_probabilities(tmp_path: Path) -> None:
    class UncalibratedClassifier(StubClassifier):
        supports_probability_output = False

    with make_client(tmp_path, UncalibratedClassifier) as client:
        response = client.post(
            "/api/predict", files={"file": ("fruit.png", make_png(), "image/png")}
        )
        assert response.status_code == 200
        result = response.json()["data"]
        assert "confidence" not in result
        assert "probabilities" not in result
