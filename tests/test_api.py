from fastapi.testclient import TestClient
from api.main import app

def test_forecast():
    response = TestClient(app).get("/forecast")
    assert response.status_code == 200
    assert response.json()["predicted_units"] > 0