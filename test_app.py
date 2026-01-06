from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_home():
    response = client.get('/')
    assert response.status_code == 200
    assert response.json() == {'message': 'Api for Linnerud is running'}

def test_predict():
    response = client.post('/predict', json={
        'Chins': 12,
        'Situps': 15,
        'jumps': 25
    })
    assert response.status_code == 200
    json_resp = response.json()
    assert 'predicted_weight' in json_resp
    assert 'predicted_waist' in json_resp
    assert 'predicted_pulse' in json_resp