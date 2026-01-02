from pydantic import BaseModel, Field
from typing import List, Optional

class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., ge=4.0, le=8.0, description="Sepal length in cm")
    sepal_width: float = Field(..., ge=2.0, le=5.0, description="Sepal width in cm")
    petal_length: float = Field(..., ge=1.0, le=7.0, description="Petal length in cm")
    petal_width: float = Field(..., ge=0.1, le=3.0, description="Petal width in cm")
    
    class Config:
        schema_extra = {
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2
            }
        }

class PredictionResponse(BaseModel):
    prediction: str = Field(..., description="Predicted flower species")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence score")
    probabilities: List[float] = Field(..., description="Probability for each class")
    
class HealthResponse(BaseModel):
    status: str
    model_version: str
    accuracy: float
    timestamp: str

class BatchPredictionRequest(BaseModel):
    samples: List[IrisFeatures]
    
class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]