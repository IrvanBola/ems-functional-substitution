# Sustitución funcional de un EMS con redes neuronales

**English summary.** Neural networks that reproduce the two outputs of an energy management system (EMS) simulated in MATLAB: motor torque and fuel cell current. TCN, GRU and LSTM models are compared with a multiple linear regression on four driving cycles, using a chronological 70/15/15 split. The selected TCN models give the lowest test error in 4 of the 8 cycle and output combinations. Linear regression still wins on torque for SC03 and US06.

## Resultados

RMSE en el conjunto de prueba. En negritas, el menor error de cada fila.

| Salida | Ciclo | TCN | GRU | LSTM | Lineal |
| --- | --- | ---: | ---: | ---: | ---: |
| Torque (Nm) | ECE15 | **0.69** | 3.16 | 3.17 | 1.95 |
| Torque (Nm) | SC03 | 2.07 | 5.22 | 4.00 | **1.48** |
| Torque (Nm) | US06 | 9.39 | 14.45 | 20.08 | **3.88** |
| Torque (Nm) | HWFET | **3.89** | 11.59 | 16.79 | 24.67 |
| Corriente (A) | ECE15 | **0.20** | 0.67 | 1.91 | 2.58 |
| Corriente (A) | SC03 | 1.53 | 0.68 | **0.49** | 3.15 |
| Corriente (A) | US06 | **5.42** | 8.77 | 14.10 | 16.39 |
| Corriente (A) | HWFET | 11.54 | 10.01 | **9.91** | 20.13 |

![RMSE del TCN y de la regresión lineal por ciclo y salida](docs/tcn_vs_lineal.png)

- **ECE15** es el ciclo mejor resuelto: el TCN tiene el menor error en ambas salidas.
- **HWFET** es donde más ayuda el TCN frente a la regresión lineal en torque: 3.89 contra 24.67 Nm.
- **La regresión lineal es mejor en torque para SC03 y US06.** Una red más compleja no siempre conviene.
- **LSTM es mejor en corriente para SC03 y HWFET.**

La comparación no es del todo pareja: para US06 y HWFET se usan variantes del TCN ajustadas para esos ciclos, mientras que GRU y LSTM aparecen en su versión base. En HWFET se usa un modelo para cada salida.

### Modelos TCN de la tabla

| Ciclo | Modelo |
| --- | --- |
| ECE15 | `TCN_EMS_ECE15` |
| SC03 | `TCN_EMS_SC03` |
| US06 | `TCN_EMS_US06_US06_FW15` |
| HWFET, torque | `TCN_EMS_HWFET_HWFET_K5` |
| HWFET, corriente | `TCN_EMS_HWFET_SO_FUEL_HWFET_FUEL_ONLY` |

Las métricas completas están en el `report.json` de cada modelo.

## Cómo funciona

Cada modelo recibe una ventana de 20 muestras de las entradas del EMS y estima `Motor_Torque_Nm` y `Fuel_Cell_Output_Current_A`. Los datos se dividen en orden temporal: 70 % para entrenamiento, 15 % para validación y 15 % para prueba.

La entrada `FC_Current_A` y la salida `Fuel_Cell_Output_Current_A` tienen nombres parecidos, pero son señales distintas.

## Estructura

| Ruta | Contenido |
| --- | --- |
| `src/ems_core.py` | Carga de datos, ventanas, modelos, entrenamiento y evaluación |
| `src/train_ems.py` | Entrena un TCN, GRU o LSTM para un ciclo |
| `src/train_single_output_model.py` | Entrena un modelo para una sola salida |
| `src/train_linear_baseline.py` | Entrena la regresión lineal |
| `src/validate_model_outputs.py` | Compara las predicciones con las salidas reales |
| `TCN/`, `GRU/`, `LSTM/`, `LINEAR/` | Modelos entrenados y sus métricas |
| `entregable_final/` | Validación final y tablas de predicción contra valor real |

## Uso

Necesitas Python con TensorFlow, scikit-learn, pandas, NumPy y Matplotlib.

Los CSV no están en el repositorio. Descárgalos de [Google Drive](https://drive.google.com/drive/folders/1_K5EO2i5ZWtqJzlib6zl8-NOGiWi2bYV?usp=sharing) y coloca las carpetas `Entradas y Salidas/` y `Entradas/` en la raíz.

```bash
# Entrenar una red
python src/train_ems.py TCN ECE15

# Entrenar un modelo de una sola salida
python src/train_single_output_model.py TCN HWFET fuel --tag HWFET_FUEL_ONLY

# Entrenar la regresión lineal
python src/train_linear_baseline.py ECE15

# Validar un modelo entrenado
python src/validate_model_outputs.py TCN TCN_EMS_ECE15
```

## Reporte

La metodología y las conclusiones completas están en [Overleaf](https://www.overleaf.com/read/gsgkmvrmzvxg#0f508a).
