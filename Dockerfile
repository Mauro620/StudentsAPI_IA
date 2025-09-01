# Usa la imagen oficial de Python 3.11
FROM python:3.11-slim

# Establece el directorio de trabajo dentro del contenedor
WORKDIR /app

# Copia los archivos de requerimientos e instálalos
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia los archivos del proyecto (incluyendo el modelo y los datos)
COPY . /app/

# Expone el puerto en el que correrá la aplicación
EXPOSE 8000

# Comando para correr la aplicación con Uvicorn
# La corrección es 'app.main:app' para que Uvicorn reconozca el paquete 'app'
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]