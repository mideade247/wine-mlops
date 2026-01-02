from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import time
from prometheus_client import make_asgi_app, Counter, Histogram
import logging

from app.schemas import (
    IrisFeatures, PredictionResponse, 
    HealthResponse, BatchPredictionRequest,
    BatchPredictionResponse
)
from app.model import iris_model

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Iris Flower Classification API",
    description="ML model to classify iris flowers into setosa, versicolor, or virginica",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus metrics
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# Custom metrics
PREDICTION_COUNTER = Counter(
    'iris_predictions_total',
    'Total number of predictions made',
    ['endpoint', 'status']
)

PREDICTION_LATENCY = Histogram(
    'iris_prediction_latency_seconds',
    'Prediction latency in seconds',
    ['endpoint']
)

ERROR_COUNTER = Counter(
    'iris_errors_total',
    'Total number of errors',
    ['error_type']
)

# Routes
@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Iris Flower Classification API",
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "predict": "/predict",
            "batch_predict": "/batch_predict",
            "metrics": "/metrics"
        },
        "model_info": {
            "accuracy": iris_model.metadata['accuracy'],
            "version": iris_model.version
        }
    }

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint"""
    try:
        health_data = iris_model.health_check()
        PREDICTION_COUNTER.labels(endpoint='health', status='success').inc()
        return health_data
    except Exception as e:
        ERROR_COUNTER.labels(error_type='health_check').inc()
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")

@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(features: IrisFeatures):
    """Predict iris flower species from features"""
    start_time = time.time()
    
    try:
        # Convert to dict
        features_dict = features.dict()
        
        # Make prediction
        result = iris_model.predict(features_dict)
        
        # Record success
        PREDICTION_COUNTER.labels(endpoint='predict', status='success').inc()
        PREDICTION_LATENCY.labels(endpoint='predict').observe(time.time() - start_time)
        
        return result
        
    except Exception as e:
        # Record error
        PREDICTION_COUNTER.labels(endpoint='predict', status='error').inc()
        ERROR_COUNTER.labels(error_type='prediction').inc()
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/batch_predict", response_model=BatchPredictionResponse, tags=["Prediction"])
async def batch_predict(request: BatchPredictionRequest):
    """Predict multiple samples at once"""
    start_time = time.time()
    
    try:
        # Convert to list of dicts
        samples = [sample.dict() for sample in request.samples]
        
        # Make predictions
        predictions = iris_model.predict_batch(samples)
        
        # Record success
        PREDICTION_COUNTER.labels(endpoint='batch_predict', status='success').inc()
        PREDICTION_LATENCY.labels(endpoint='batch_predict').observe(time.time() - start_time)
        
        return {"predictions": predictions}
        
    except Exception as e:
        # Record error
        PREDICTION_COUNTER.labels(endpoint='batch_predict', status='error').inc()
        ERROR_COUNTER.labels(error_type='batch_prediction').inc()
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.get("/model-info", tags=["Model"])
async def model_info():
    """Get detailed model information"""
    return {
        "model_type": iris_model.metadata['model_type'],
        "accuracy": iris_model.metadata['accuracy'],
        "n_samples": iris_model.metadata['n_samples'],
        "feature_names": iris_model.feature_names,
        "target_names": iris_model.target_names,
        "version": iris_model.version
    }

# Error handler
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    ERROR_COUNTER.labels(error_type='unhandled').inc()
    return JSONResponse(
        status_code=500,
        content={"message": f"Internal server error: {str(exc)}"}
    )

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )