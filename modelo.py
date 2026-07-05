import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

print("====================================")
print("Cargando dataset")

ruta_dataset = 'dataset_modelo.csv'
df = pd.read_csv(ruta_dataset)

columnas_predictoras = [
    'es_mujer', 
    'prioritario', 
    'alto_rendimiento', 
    'vacantes', 
    'total_postulantes', 
    'ratio_ingreso'
] 

X = df[columnas_predictoras].fillna(0).astype(float)
y = df['EXITO_PRIMERA_PREF'].fillna(0).astype(int)

print("====================================")
print("Dividiendo conjunto de datos (Train/Test)")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print("====================================")
print("Entrenando regresión logística")

modelo = LogisticRegression(max_iter=2000)
modelo.fit(X_train, y_train)

print("====================================")
print("Evaluando el modelo")

predicciones = modelo.predict(X_test)
precision = accuracy_score(y_test, predicciones)

print("====================================")
print(f"\nPrecisión (Accuracy) del modelo: {precision * 100:.2f}%")
print("====================================")
print("\nReporte de Clasificación:")
print(classification_report(y_test, predicciones))
print("====================================")