import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import accuracy_score, classification_report

print("====================================")
print("Cargando dataset")

ruta_dataset = 'dataset_modelo.csv'
df = pd.read_csv(ruta_dataset)

df['ratio_favorable'] = (df['ratio_ingreso'] >= 0.5).astype(int)

# Definir variables predictoras y objetivo
columnas_predictoras = ['es_mujer', 'prioritario', 'alto_rendimiento', 'ratio_favorable'] 

X = df[columnas_predictoras].fillna(0).astype(int)
y = df['EXITO_PRIMERA_PREF'].fillna(0).astype(int)

# Dividir los datos 70% entrenamiento y 30% prueba
print("====================================")
print("Dividiendo conjunto de datos (Train/Test)")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Entrenamiento
print("====================================")
print("Entrenando Bernoulli Naïve Bayes")

modelo = BernoulliNB()
modelo.fit(X_train, y_train)

# Evaluar resultados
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
