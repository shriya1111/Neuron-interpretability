"""Unexpected server errors must come back as JSON with CORS headers (not a bare 500 the browser reports as 'cannot reach backend')."""

from fastapi.testclient import TestClient


def test_unexpected_error_is_json_with_cors():
    from main import app

    @app.get("/__boom")
    def boom():
        raise RuntimeError("kaboom")

    c = TestClient(app, raise_server_exceptions=False)
    r = c.get("/__boom", headers={"Origin": "http://localhost:3000"})
    assert r.status_code == 500
    assert "RuntimeError: kaboom" in r.json()["detail"]
    assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_wrap_turns_unexpected_errors_into_json():
    from fastapi import HTTPException
    from api.routes import _wrap
    try:
        _wrap(lambda: (_ for _ in ()).throw(ModuleNotFoundError("No module named 'datasets'")))
    except HTTPException as e:
        assert e.status_code == 500 and "ModuleNotFoundError" in e.detail
    else:
        raise AssertionError("expected HTTPException")
