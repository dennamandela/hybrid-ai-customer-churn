# Day 7 — Model Serialization & FastAPI Serving

## Overview

**Phase:** AI Engineering Foundations  
**Project:** Customer Churn Prediction  
**Status:** Implementation completed

The objective of this session was to transform the previously trained customer churn classification model into a reusable HTTP inference service.

The selected model configuration from Day 6 was preserved without additional hyperparameter or decision threshold tuning.

## 1. Learning Objectives

- Understand model serialization and deserialization.
- Separate model training from inference.
- Persist a fitted preprocessing and classification pipeline.
- Manage model configuration through metadata.
- Implement a REST API using FastAPI.
- Validate API requests and responses.
- Understand application lifecycle and dependency failure handling.

## 2. Technology Stack

| Technology | Version |
|---|---|
| Python | 3.14.10 |
| Scikit-learn | 1.9.1 |
| NumPy | 2.5.5 |
| Pandas | 3.1.2 |
| Joblib | 1.6.0 |
| FastAPI | 0.168.1 |
| Uvicorn | 0.58.0 |
| Pydantic | 2.14.4 |

## 3. Model Configuration

| Parameter | Value |
|---|---|
| Model name | customer-churn-classifier |
| Model version | 1.0.0 |
| Algorithm | Logistic Regression |
| Preprocessing | StandardScaler |
| Class weight | balanced |
| Decision threshold | 0.45 |
| Training records | 1,000 |
| Training dataset | customer_churn_v2.csv |

Input features:

- age
- monthly_bill
- tenure_months

The independent evaluation dataset was excluded from model training.

## 4. Model Serialization

Implementation: `src/day7_train_and_save.py`

The complete fitted Scikit-learn pipeline was serialized using Joblib. This preserves both the learned preprocessing parameters and the trained classifier.

Generated artifacts:

| Artifact | Size | Purpose |
|---|---:|---|
| churn_model.joblib | 1,713 bytes | Serialized model pipeline |
| metadata.json | 688 bytes | Model configuration and dependency versions |

The metadata contains the model version, feature names, decision threshold, training timestamp, dataset information, and library versions.

## 5. Model Deserialization and Local Inference

Implementation: `src/day7_load_and_predict.py`

The inference script loads the serialized model and metadata without reading the training dataset or retraining the classifier.

The positive-class probability is extracted using the model's class ordering. The configured decision threshold is then applied explicitly.

### Inference Results

| Age | Monthly Bill | Tenure | Churn Probability | Prediction |
|---:|---:|---:|---:|---|
| 25 | 450,000 | 3 | 0.885719 | Churn |
| 45 | 100,000 | 48 | 0.099798 | Not Churn |
| 30 | 250,000 | 24 | 0.433967 | Not Churn |

The third customer demonstrates the effect of the decision threshold. A probability of approximately 0.434 remains below the configured threshold of 0.45.

## 6. FastAPI Implementation

Implementation: `app/main.py`

The fitted model is loaded during the FastAPI application lifespan and stored in application state.

This design avoids repeated artifact loading and model retraining during HTTP requests.

### Architecture

```text
Offline Training
    |
    +-- StandardScaler
    +-- Balanced Logistic Regression
    |
    +-- churn_model.joblib
    +-- metadata.json
              |
        Application Startup
              |
        In-memory Pipeline
              |
HTTP Request -> Pydantic Validation
              |
         Model Inference
              |
        Decision Threshold
              |
         JSON Response
```

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Service readiness information |
| POST | /predict | Customer churn inference |
| GET | /docs | Interactive Swagger documentation |
| GET | /redoc | API reference |
| GET | /openapi.json | OpenAPI specification |

### Example Request

```json
{
    "age": 25,
    "monthly_bill": 450000,
    "tenure_months": 3
}
```

### Expected Response

```json
{
    "model_version": "1.0.0",
    "churn_probability": 0.885719,
    "decision_threshold": 0.45,
    "predicted_churn": 1,
    "prediction_label": "Churn"
}
```

## 7. Request Validation

Pydantic is used to validate incoming requests before inference.

| Feature | Type | Minimum | Maximum |
|---|---|---:|---:|
| age | Integer | 18 | 65 |
| monthly_bill | Integer | 50,000 | 500,000 |
| tenure_months | Integer | 1 | 60 |

Strict validation prevents implicit type conversion, while unexpected fields are rejected.

These constraints represent the synthetic dataset's feature ranges rather than real-world business requirements.

## 8. Manual Testing

| Test Case | Scenario | Result |
|---|---|---|
| TC-01 | Health check | PASS |
| TC-02 | Churn prediction | PASS |
| TC-03 | Not Churn prediction | PASS |
| TC-04 | Near-threshold prediction | PASS |
| TC-05 | Invalid age | PASS |
| TC-06 | Missing required field | PASS |
| TC-07 | Invalid data type | PASS |
| TC-08 | Unexpected field | PASS |
| TC-09 | Minimum and maximum boundary values | PASS |
| TC-10 | Missing model artifact and recovery | PASS |

All ten manual test scenarios were reported as matching their expected behavior.

The application startup logs confirmed successful model loading, and the health endpoint returned HTTP 200.

## 9. Engineering and Security Considerations

- Training and inference are separate processes.
- Preprocessing remains consistent through the serialized pipeline.
- The decision threshold is managed through metadata.
- Model loading occurs during application startup.
- Missing model artifacts prevent successful application startup.
- Scikit-learn version compatibility is checked before deserialization.
- Joblib artifacts must only be loaded from trusted sources.
- The service is bound to localhost for development.

## 10. DevOps and AI Infrastructure Relevance

This implementation introduces several concepts relevant to operating AI workloads:

- Model artifacts and versioning.
- Application startup dependencies.
- Service readiness.
- Runtime configuration.
- HTTP API contracts.
- Dependency failure and recovery.
- Separation of build-time and runtime processes.

These concepts provide a foundation for future model deployment, containerization, Kubernetes readiness probes, model registries, and inference observability.

## 11. Current Limitations

- The model was trained and evaluated using synthetic data.
- Predicted probabilities have not been calibrated.
- Testing is currently manual.
- Authentication and rate limiting are not implemented.
- Structured logging and inference metrics are not implemented.
- Production scalability and performance have not been evaluated.
- Model artifact integrity verification is not implemented.

The service is a learning implementation, not a production-ready ML system.

## 12. Key Takeaways

A trained model is only one component of an AI application. Delivering model predictions reliably also requires artifact management, dependency compatibility, input validation, application lifecycle management, and testing.

Separating training from inference enables the model to be served as an independent application without repeating the training process.

## 13. Next Session

Day 8 — Python Application Engineering and Testing

- Refactor application structure.
- Separate schemas and inference logic.
- Improve separation of concerns.
- Implement automated tests using Pytest.
- Introduce safe application logging.

## References

- https://scikit-learn.org/stable/model_persistence.html
- https://joblib.readthedocs.io/en/latest/persistence.html
- https://fastapi.tiangolo.com/tutorial/
- https://fastapi.tiangolo.com/advanced/events/
- https://fastapi.tiangolo.com/tutorial/testing/
- https://docs.pydantic.dev/latest/concepts/strict_mode/
- https://www.uvicorn.org/