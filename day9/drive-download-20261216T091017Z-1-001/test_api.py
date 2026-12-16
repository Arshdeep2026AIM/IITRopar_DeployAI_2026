"""Tests run locally without needing Docker: python -m pytest -q"""
import csv
from pathlib import Path

from fastapi.testclient import TestClient
from app import app

client = TestClient(app)
ROOT = Path(__file__).resolve().parent


def sample_pixels():
    with open(ROOT / 'example_digit_8x8.csv', newline='') as f:
        return [[float(value) for value in row] for row in csv.reader(f)]


def test_health():
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json()['model_loaded'] is True


def test_metadata():
    response = client.get('/metadata')
    assert response.status_code == 200
    assert response.json()['input_shape'] == [8, 8]


def test_predict():
    response = client.post('/predict', json={'pixels': sample_pixels()})
    assert response.status_code == 200
    body = response.json()
    assert body['digit'] == 5
    assert len(body['probabilities']) == 10
    assert abs(sum(body['probabilities']) - 1) < 1e-5


def test_bad_shape_is_rejected():
    response = client.post('/predict', json={'pixels': [[1, 2, 3]]})
    assert response.status_code == 422


def test_out_of_range_is_rejected():
    grid = sample_pixels()
    grid[0][0] = 99
    response = client.post('/predict', json={'pixels': grid})
    assert response.status_code == 422
