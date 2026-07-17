import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
#Comentario pull request
from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score

# Estandarización de variables para mejorar convergencia del modelo
from sklearn.preprocessing import StandardScaler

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

# Estandarización de variables para mejorar convergencia del modelo
print("====================================")
print("Estandarizando variables predictoras")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("====================================")
print("Entrenando regresión logística")

modelo = LogisticRegression(max_iter=2000)
modelo.fit(X_train_scaled, y_train)

print("====================================")
print("Evaluando el modelo")

predicciones = modelo.predict(X_test_scaled)


#Comentario pull request
precision = accuracy_score(y_test, predicciones)
precision_metric = precision_score(y_test, predicciones) 
recall_metric = recall_score(y_test, predicciones)


print("====================================")
print(f"\nPrecisión (Accuracy) del modelo: {precision * 100:.2f}%")
print("====================================")
print("\nReporte de Clasificación:")
print(classification_report(y_test, predicciones))
print("====================================")

# Estandarización de variables para mejorar convergencia del modelo
print("====================================")
print("Importancia de variables (coeficientes estandarizados):")
coeficientes = pd.Series(modelo.coef_[0], index=columnas_predictoras).sort_values(key=abs, ascending=False)
print(coeficientes)
print("====================================")

# Estandarización de variables para mejorar convergencia del modelo
print("====================================")
print("Exportando resultados a CSV")

#Comentario pull request
resultados = pd.DataFrame({
    'metrica': ['accuracy', 'precision', 'recall'],
    'valor': [precision, precision_metric, recall_metric]
})
resultados.to_csv('resultados_regresion.csv', index=False)

coeficientes.to_csv('coeficientes_regresion.csv', header=['coeficiente'])

print("Archivos generados: resultados_regresion.csv, coeficientes_regresion.csv")
print("====================================")