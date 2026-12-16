"""Call a running service after `uvicorn app:app` or `docker run`.

Run: python test_running_api.py
"""
import csv
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = 'http://127.0.0.1:8000'
with (ROOT / 'example_digit_8x8.csv').open(newline='') as f:
    pixels = [[float(value) for value in row] for row in csv.reader(f)]

for path in ('/health', '/metadata'):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        print(path, json.loads(r.read()))

body = json.dumps({'pixels': pixels}).encode()
req = urllib.request.Request(BASE + '/predict', data=body, headers={'Content-Type':'application/json'}, method='POST')
with urllib.request.urlopen(req, timeout=15) as r:
    result = json.loads(r.read())
    print('/predict', {'digit': result['digit'], 'confidence': round(result['confidence'], 4)})
