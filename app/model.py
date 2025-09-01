import joblib
import pandas as pd
import os

class StudentsPerformancePredictor:
    def __init__(self):
        # La ruta del modelo, un nivel arriba del directorio 'app'
        model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'model.pkl')
        self.pipeline = self._load_model(model_path)
        
        # Mapeo de nombres de columnas de Pydantic a los nombres originales
        self.column_mapping = {
            'gender': 'gender',
            'race_ethnicity': 'race/ethnicity',
            'parental_level_of_education': 'parental_level_of_education',
            'lunch': 'lunch',
            'test_preparation_course': 'test_preparation_course',
            'reading_score': 'reading_score',
            'writing_score': 'writing_score'
        }

    def _load_model(self, path):
        """Carga el pipeline completo desde un archivo .pkl."""
        try:
            return joblib.load(path)
        except FileNotFoundError:
            raise FileNotFoundError(f"Error: El archivo del modelo no se encuentra en {path}. Asegúrate de que model.pkl está en el directorio raíz del proyecto.")

    def predict(self, data: dict) -> float:
        """
        Realiza una predicción en base a los datos proporcionados.
        Asegura que los nombres de las columnas coincidan con los del modelo entrenado.
        """
        # Crea un DataFrame y renombra las columnas usando el mapeo
        # Esto asegura que los nombres de las columnas coincidan con los del modelo
        input_df = pd.DataFrame([data]).rename(columns=self.column_mapping)
        
        prediction = self.pipeline.predict(input_df)[0]
        return float(prediction)