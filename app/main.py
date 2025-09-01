from fastapi import FastAPI
from pydantic import BaseModel
from .model import StudentsPerformancePredictor
import joblib
from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd
import os

app = FastAPI()
predictor = StudentsPerformancePredictor()

class PredictionRequest(BaseModel):
    gender: str
    race_ethnicity: str
    parental_level_of_education: str
    lunch: str
    test_preparation_course: str
    reading_score: int
    writing_score: int

@app.get("/")
def read_root():
    return {"message": "API de predicción de Students Performance"}

@app.post("/predict")
def predict_math_score(request: PredictionRequest):
    try:
        data = request.dict()
        prediction = predictor.predict(data)
        return {"predicted_math_score": prediction}
    except FileNotFoundError as e:
        return {"error": str(e)}
    except Exception as e:
        return {"error": f"Ocurrió un error al procesar la solicitud: {str(e)}"}

@app.get("/stats")
def get_model_stats():
    """
    Endpoint para obtener las estadísticas del modelo.
    """
    try:
        # Cargar el modelo para obtener las métricas
        pipeline = joblib.load('model.pkl')
        
        # Cargar los datos y preparar X y y
        df = pd.read_csv('StudentsPerformance.csv')
        # Renombrar las columnas para que coincidan con el modelo entrenado
        df.columns = df.columns.str.replace(' ', '_')
        
        X = df.drop('math_score', axis=1)
        y = df['math_score']
        
        # Evaluar el modelo en los datos completos
        y_pred = pipeline.predict(X)
        mse = mean_squared_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        
        return {
            "model_name": "RandomForestRegressor",
            "metrics": {
                "mean_squared_error": round(mse, 4),
                "r2_score": round(r2, 4)
            }
        }
    except Exception as e:
        return {"error": f"Error al cargar las estadísticas del modelo: {str(e)}"}