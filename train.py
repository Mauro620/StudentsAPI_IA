import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.exceptions import NotFittedError

# Variables globales para el nombre de las columnas
CATEGORICAL_FEATURES = ['gender', 'race_ethnicity', 'parental_level_of_education', 'lunch', 'test_preparation_course']
NUMERICAL_FEATURES = ['reading_score', 'writing_score']
TARGET = 'math_score'

def load_data(file_path):
    """Carga los datos y renombra las columnas."""
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.replace(' ', '_')
    return df

def create_preprocessor():
    """Crea un ColumnTransformer para preprocesar los datos."""
    preprocessor = ColumnTransformer(
        transformers=[
            ('onehot', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL_FEATURES)
        ],
        remainder='passthrough'
    )
    return preprocessor

def train_and_evaluate_model(df):
    """
    Entrena el modelo de Random Forest Regressor y evalúa su rendimiento.
    """
    X = df.drop(TARGET, axis=1)
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    preprocessor = create_preprocessor()
    
    # Define los hiperparámetros del GridSearchCV
    param_grid = {
        'regressor__n_estimators': [50, 100, 200],
        'regressor__max_depth': [5, 10, None],
        'regressor__min_samples_leaf': [1, 2, 4]
    }
    
    # Crea el pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(random_state=42))
    ])
    
    # Configura GridSearchCV
    grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
    
    print("--- Ejecutando GridSearchCV para encontrar los mejores hiperparámetros ---")
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    print("--- Búsqueda finalizada ---")
    print(f"Mejores hiperparámetros encontrados: {grid_search.best_params_}")
    print(f"Mejor MSE (promedio de validación cruzada): {-grid_search.best_score_:.4f}")
    
    # Evalúa el modelo en el conjunto de prueba
    y_pred = best_model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"MSE del mejor modelo en los datos de prueba: {mse:.4f}")
    print(f"R-squared (R2) en los datos de prueba: {r2:.4f}")
    
    # Genera gráficos de estadísticas
    # ACCESO AL PREPROCESADOR YA AJUSTADO DEL MEJOR MODELO
    fitted_preprocessor = best_model.named_steps['preprocessor']
    plot_residuals(y_test, y_pred)
    plot_feature_importances(best_model, fitted_preprocessor)
    
    # Guarda el mejor modelo
    joblib.dump(best_model, 'model.pkl')
    print("Modelo guardado como 'model.pkl'.")
    
    return {'mse': mse, 'r2_score': r2}

def plot_residuals(y_true, y_pred):
    """Genera un gráfico de residuos y lo guarda."""
    residuals = y_true - y_pred
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=y_pred, y=residuals)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.title('Gráfico de Residuos')
    plt.xlabel('Predicciones')
    plt.ylabel('Residuos (Actual - Predicción)')
    plt.savefig('residuals.png')
    print("Gráfico de residuos guardado como 'residuals.png'.")

def plot_feature_importances(model, fitted_preprocessor):
    """
    Genera un gráfico de la importancia de las características y lo guarda.
    Recibe el pipeline ajustado y el preprocesador ajustado.
    """
    if hasattr(model['regressor'], 'feature_importances_'):
        importances = model['regressor'].feature_importances_
        
        # Obtener los nombres de las características preprocesadas
        feature_labels = fitted_preprocessor.get_feature_names_out()
        
        # Simplifica los nombres de las características
        feature_labels = [label.replace('onehot__', '').replace('remainder__', '') for label in feature_labels]
        
        # Crear DataFrame para visualización
        feature_importance_df = pd.DataFrame({
            'feature': feature_labels,
            'importance': importances
        }).sort_values(by='importance', ascending=False)
        
        plt.figure(figsize=(12, 8))
        sns.barplot(x='importance', y='feature', data=feature_importance_df)
        plt.title('Importancia de las Características')
        plt.tight_layout()
        plt.savefig('feature_importances.png')
        print("Gráfico de importancia de características guardado como 'feature_importances.png'.")

if __name__ == '__main__':
    data_path = 'StudentsPerformance.csv'
    df_students = load_data(data_path)
    stats = train_and_evaluate_model(df_students)
    print("\nEstadísticas del modelo:")
    print(f"  MSE: {stats['mse']:.4f}")
    print(f"  R2 Score: {stats['r2_score']:.4f}")