# EMS_REPO_2026-08-10

REPO esencial del proyecto de sustitución funcional de un `Energy Management System (EMS)` simulado en MATLAB mediante modelos de inteligencia artificial.

## Datos compartidos

Los archivos CSV de entradas y de entradas-salidas se encuentran disponibles en la carpeta compartida de Google Drive:

- Google Drive: <https://drive.google.com/drive/folders/1_K5EO2i5ZWtqJzlib6zl8-NOGiWi2bYV?usp=sharing>

## Documentación

Además del código y los modelos, este repositorio incluye una versión documentada del trabajo:

- `reporte/`
  Documento principal en LaTeX con metodología, resultados, comparación de modelos y conclusiones.

Como referencia en línea, el mismo trabajo también se puede consultar en Overleaf:

- Overleaf: <https://www.overleaf.com/read/gsgkmvrmzvxg#0f508a>

Esta documentación reúne el contexto del proyecto, la justificación de las arquitecturas evaluadas, la comparación con el baseline multilineal y los resultados finales por ciclo.

## Objetivo

Usar variables de entrada del EMS simulado para predecir sus dos salidas principales:

- `Motor_Torque_Nm`
- `Fuel_Cell_Output_Current_A`

El enfoque del proyecto es de sustitución funcional entrada-salida: dado un conjunto de entradas del EMS, el modelo aproxima las salidas que entregaría el sistema original en MATLAB.

## Qué contiene esta carpeta

### Código esencial

En `src/` se incluyen solo los scripts principales:

- `ems_core.py`
  Núcleo del proyecto. Carga datos, normaliza, crea ventanas temporales, construye modelos y ejecuta entrenamiento/evaluación.
- `train_ems.py`
  Entrena modelos `TCN`, `GRU` o `LSTM` por ciclo.
- `validate_model_outputs.py`
  Valida un modelo usando entradas reales y compara las salidas predichas.
- `extract_20_steps.py`
  Genera archivos de entrada aleatorias para pruebas de validacion rápidas.
- `train_single_output_model.py`
  Entrena modelos de salida única, útil especialmente para el refinamiento de `HWFET`.
- `linear_baseline.py`
  Implementa la línea base de regresión lineal múltiple usando la misma ventana temporal del proyecto.
- `train_linear_baseline.py`
  Lanza el entrenamiento del baseline multilineal por ciclo.
- `results_paths.py`
  Maneja rutas y nombres de resultados.

### Modelos incluidos

Se incluyen carpetas de modelos en:

- `TCN/models/`
- `GRU/models/`
- `LSTM/models/`
- `LINEAR/models/`

Aquí están tanto los mejores modelos finales como algunos modelos base necesarios para referencia.

## Mejores modelos finales del proyecto

- `ECE15`: `TCN_EMS_ECE15`
- `SC03`: `TCN_EMS_SC03`
- `US06`: `TCN_EMS_US06_US06_FW15`
- `HWFET`: solución híbrida usando
  - `TCN_EMS_HWFET_HWFET_K5` para torque
  - `TCN_EMS_HWFET_SO_FUEL_HWFET_FUEL_ONLY` para fuel cell

## Datos incluidos

### Entradas para prueba

En `Entradas/` solo se dejaron los archivos de entrada por ciclo:

- `Cycle(ECE15)_inputs.csv`
- `Cycle(SC03)_inputs.csv`
- `Cycle(US06)_inputs.csv`
- `Cycle(HWFET)_inputs.csv`

Estos archivos sirven para probar inferencia sin cargar toda la carpeta de validaciones antiguas.

### Datos fuente de entrenamiento

En `Entradas y Salidas/` están los CSV completos necesarios para entrenamiento o reproducción del trabajo en los cuatro ciclos principales:

- `ECE15`
- `SC03`
- `US06`
- `HWFET`

## Evidencia final incluida

En `entregable_final/` se dejó solo evidencia útil y compacta:

- `demo_final.py`
  Script de demostración del flujo final.
- `generate_prediction_evidence_tables.py`
  Genera tablas compactas para comparar predicción vs salida real.
- `tabla_maestra_mejores_modelos_2026-08-04.txt`
  Resumen de los mejores modelos finales.
- `validacion_final_reporte_2026-08-05.json`
  Resumen estructurado de validación final.
- `evidencia_tablas_2026-08-05/`
  Tablas de evidencia para revisión rápida.

## Uso básico

### Entrenar un modelo

```bash
python src/train_ems.py TCN ECE15
python src/train_ems.py GRU US06
python src/train_ems.py LSTM HWFET
```

### Validar un modelo

```bash
python src/validate_model_outputs.py TCN TCN_EMS_ECE15
python src/validate_model_outputs.py TCN TCN_EMS_US06_US06_FW15
```

### Entrenar una variante de salida única

```bash
python src/train_single_output_model.py TCN HWFET fuel --tag HWFET_FUEL_ONLY
```

### Entrenar el baseline multilineal

```bash
python src/train_linear_baseline.py ECE15
python src/train_linear_baseline.py US06
```
