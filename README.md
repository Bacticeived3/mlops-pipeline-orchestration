# MLOps Pipeline Orchestration

This repository showcases an end-to-end MLOps pipeline designed for robust and reproducible machine learning workflows. It integrates tools for experiment tracking (MLflow), data versioning (DVC), and containerization (Docker/Kubernetes) to streamline the development and deployment of ML models.

## Features
- Automated model training and evaluation
- Experiment tracking with MLflow
- Data and model versioning with DVC
- CI/CD integration for ML pipelines
- Containerization with Docker
- Deployment to Kubernetes (example manifests)

## Setup
```bash
pip install -r requirements.txt
```

## Usage
```bash
# Example: Run MLflow experiment
mlflow run . -P alpha=0.5
```
