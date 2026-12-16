# DeployAI 2026 | Day 9: Containerized & Scalable AI

**Date:** 16 December 2026  
**Speaker:** Mr. Haroon Ansari, LinkedIn (as listed in the programme)  
**Project:** Turn the trained Day 3 PyTorch digit classifier into a FastAPI service, then package it with Docker.

## Files

- `DeployAI_Day9_Theory.pptx/.pdf`: 32 visual slides on APIs, Docker and scaling basics.
- `DeployAI_Day9_HandsOn.pptx/.pdf`: 23 practical slides.
- `DeployAI_Day9_Complete.pptx/.pdf`: 55-slide combined deck.
- `DeployAI_Day9_One_HandsOn.ipynb`: one shared, beginner-friendly 16-code-cell notebook.
- `app.py`: production-style local FastAPI example, with input validation.
- `model_def.py`, `digit_model_weights.pt`, `digit_model_config.json`: original Day 3 model and configuration, used without retraining.
- `example_digit_8x8.csv` and `sample_request.json`: example digit requests.
- `test_api.py`: local API test suite.
- `test_running_api.py`: HTTP client smoke test for a running FastAPI app or container.
- `Dockerfile`, `.dockerignore`, `compose.yaml`, `requirements.txt`: container setup.
- `requirements_lab.txt`: notebook and testing dependencies.
- `DeployAI_Day9_Quick_Start.pdf`: condensed participant guide.

## Step 1: Test locally (without Docker)

Open a terminal **in this folder**. Create a Python virtual environment if desired, then run:

```bash
python -m pip install -r requirements_lab.txt
python -m pytest -q test_api.py
jupyter notebook DeployAI_Day9_One_HandsOn.ipynb
```

Optionally start the API on your laptop:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Visit http://127.0.0.1:8000/docs . In a second terminal run `python test_running_api.py`.

## Step 2: Build and run in Docker

Install **Docker Desktop** (Windows/macOS) or **Docker Engine** (Linux), and ensure Docker is running. In the same project folder:

```bash
docker build -t deployai-digit-api:day9 .
docker run --rm -p 8000:8000 deployai-digit-api:day9
```

Open http://127.0.0.1:8000/docs . In another terminal run:

```bash
python test_running_api.py
```

To use port 8001 on the laptop:

```bash
docker run --rm -p 8001:8000 deployai-digit-api:day9
```

The Dockerfile installs a CPU-only PyTorch build; the **first build requires internet**, may take time, and produces an image much larger than the small model checkpoint. To stop a foreground container, press Ctrl+C.

## Model API contract

- `GET /health`: `{"status":"ok","model_loaded":true}`
- `GET /metadata`: expected input and preprocessing
- `POST /predict`: `{"pixels":[[eight numbers], ... eight rows]}`
- Raw grid must be exactly 8x8 and contain only finite values in `[0,16]`.
- Preprocessing divides pixels by 16 and flattens to `[1,64]`.
- Output contains `digit`, `confidence`, and ten `probabilities`.
- Expected supplied example: predicted **5**, softmax score approximately **0.9816**.

### Notes about verification

**Verified in the build environment:** The pretrained Day 3 checkpoint loads, the local FastAPI TestClient produces expected output, 5 automated API tests pass, and the 16 notebook code cells execute.

**Not verified here:** Docker image building and running. Docker Engine/Desktop is not installed in this environment. Learners must execute the Docker commands themselves. The Dockerfile was reviewed but not container-tested.

### Safety and scaling

This is a local classroom service without authentication; do not expose it to the public internet. Docker packages the app, but scaling to multiple replicas would require routing and orchestration.

## Official background

- https://fastapi.tiangolo.com/deployment/docker/
- https://docs.docker.com/guides/python/
- https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html
