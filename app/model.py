import joblib
import json
import numpy as np
from typing import Dict, List, Any
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class IrisModel:
    def __init__(self, model_path: str = "models/iris_model.pkl"):
        try:
            # Load model
            self.model = joblib.load(model_path)
            logger.info(f"✅ Model loaded from {model_path}")
            
            # Load metadata
            with open('models/metadata.json', 'r') as f:
                self.metadata = json.load(f)
                
            self.feature_names = self.metadata['feature_names']
            self.target_names = self.metadata['target_names']
            self.version = self.metadata['version']
            
        except Exception as e:
            logger.error(f"❌ Failed to load model: {e}")
            raise
    
    def predict(self, features: Dict[str, float]) -> Dict[str, Any]:
        """Predict single sample"""
        try:
            # Convert features to array in correct order
            input_array = np.array([[
                features['sepal_length'],
                features['sepal_width'],
                features['petal_length'],
                features['petal_width']
            ]])
            
            # Get prediction and probabilities
            prediction_idx = self.model.predict(input_array)[0]
            probabilities = self.model.predict_proba(input_array)[0]
            
            # Get class name
            prediction = self.target_names[prediction_idx]
            confidence = float(probabilities[prediction_idx])
            
            return {
                "prediction": prediction,
                "confidence": round(confidence, 3),
                "probabilities": [round(p, 3) for p in probabilities.tolist()]
            }
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise
    
    def predict_batch(self, samples: List[Dict[str, float]]) -> List[Dict[str, Any]]:
        """Predict multiple samples"""
        try:
            # Convert to numpy array
            input_array = np.array([[
                s['sepal_length'],
                s['sepal_width'],
                s['petal_length'],
                s['petal_width']
            ] for s in samples])
            
            # Get predictions
            predictions_idx = self.model.predict(input_array)
            probabilities = self.model.predict_proba(input_array)
            
            results = []
            for i, pred_idx in enumerate(predictions_idx):
                results.append({
                    "prediction": self.target_names[pred_idx],
                    "confidence": round(float(probabilities[i][pred_idx]), 3),
                    "probabilities": [round(p, 3) for p in probabilities[i].tolist()]
                })
            
            return results
            
        except Exception as e:
            logger.error(f"Batch prediction failed: {e}")
            raise
    
    def health_check(self) -> Dict[str, Any]:
        """Return model health information"""
        return {
            "status": "healthy",
            "model_version": self.version,
            "accuracy": self.metadata['accuracy'],
            "target_names": self.target_names,
            "feature_names": self.feature_names,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }

# Create singleton instance
iris_model = IrisModel()