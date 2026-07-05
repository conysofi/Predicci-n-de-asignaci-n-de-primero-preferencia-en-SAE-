# Predicción SAE 

## Descripción del Proyecto

Este proyecto de Machine Learning consiste en un modelo de clasificación que busca predecir si un estudiante será asignado a su primera preferencia en el Sistema de Admisión Escolar (SAE). 

Cada rama del proyecto con el inicio "modelo" incluye un script de python con la generación del modelo predictivo. Cada rama considera una técnica distinta siendo estas regresión, random forest y bernoulli.

El repositorio incluye la base de datos utilizada para los modelos. Los datos están extraídos desde la sección de datos abiertos del ministerio de educación.

## Instrucciones de Ejecución
Para probar los modelos, es necesario tener las siguientes librerías:
`pip install pandas scikit-learn matplotlib`

Luego, se ejecuta el script del modelo desde la raíz del proyecto:
`python scripts/modelo.py`

## Rama modelo_randomforest
Esta rama contiene exclusivamente la implementación del algoritmo Random Forest Classifier para evaluar la precisión de asignación utilizando las variables de género, prioridad y alto rendimiento.

## Rama modelo_regresion
Esta rama contiene exclusivamente la implementación del algoritmo de Regresión Lineal para evaluar la precisión de asignación utilizando las variables de género, prioridad y alto rendimiento.

## Rama modelo_bernoullib
Esta rama contiene exclusivamente la implementación del algoritmo Bernoulli Naïve Bayes para evaluar la precisión de asignación utilizando las variables de género, prioridad y alto rendimiento.


