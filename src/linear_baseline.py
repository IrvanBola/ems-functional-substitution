"""
Linea base de regresion lineal multiple para el proyecto EMS.

La idea es usar exactamente las mismas entradas y la misma ventana temporal
que los modelos secuenciales, pero con un modelo lineal simple sobre la
ventana aplanada.
"""

from __future__ import annotations

import json
import os
import pickle
import time

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

from ems_core import (
    DATA_DIR,
    INPUT_COLS,
    MODEL_FAMILIES,
    OUTPUT_NAMES,
    ROOT_DIR,
    WINDOW_SIZE,
    create_sequences,
    extract_cycle_name,
    load_data,
    normalize_data,
    temporal_split,
)


LINEAR_MODELS_DIR = os.path.join(ROOT_DIR, "LINEAR", "models")
LINEAR_PREFIX = "LINEAR_EMS_"


def linear_model_dir(model_name: str) -> str:
    return os.path.join(LINEAR_MODELS_DIR, model_name)


def flatten_windows(X_seq: np.ndarray) -> np.ndarray:
    return X_seq.reshape(X_seq.shape[0], -1)


def build_linear_model() -> LinearRegression:
    return LinearRegression()


def print_stage(model_name: str, percent: int, message: str):
    print(f"[{percent:>3}%] {model_name} | {message}")


def save_linear_artifacts(model, scaler_X, scaler_Y, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "model.pkl"), "wb") as fp:
        pickle.dump(model, fp)
    with open(os.path.join(output_dir, "scaler_X.pkl"), "wb") as fp:
        pickle.dump(scaler_X, fp)
    with open(os.path.join(output_dir, "scaler_Y.pkl"), "wb") as fp:
        pickle.dump(scaler_Y, fp)


def save_linear_metadata(output_dir: str, metadata: dict):
    with open(os.path.join(output_dir, "metadata.json"), "w", encoding="utf-8") as fp:
        json.dump(metadata, fp, indent=2, ensure_ascii=False)


def save_linear_report(output_dir: str, report_data: dict):
    with open(os.path.join(output_dir, "report.json"), "w", encoding="utf-8") as fp:
        json.dump(report_data, fp, indent=2, ensure_ascii=False)

    with open(os.path.join(output_dir, "report.txt"), "w", encoding="utf-8") as fp:
        fp.write(f"{'='*60}\n")
        fp.write(f"  REPORTE DE ENTRENAMIENTO - {report_data['model_name']}\n")
        fp.write(f"{'='*60}\n\n")
        fp.write("Familia              : LINEAR\n")
        fp.write(f"Ciclo                : {report_data['cycle']}\n")
        fp.write(f"Window size          : {report_data['window_size']}\n")
        fp.write(f"Train samples        : {report_data['samples']['train']:,}\n")
        fp.write(f"Val samples          : {report_data['samples']['val']:,}\n")
        fp.write(f"Test samples         : {report_data['samples']['test']:,}\n")
        fp.write(f"Tiempo entrenamiento : {report_data['train_time_sec']:.2f} s\n\n")
        fp.write("Metricas en Test:\n")
        for var, vals in report_data["metrics"].items():
            fp.write(f"  {var}:\n")
            fp.write(f"    RMSE = {vals['RMSE']:.4f}\n")
            fp.write(f"    R2   = {vals['R2']:.4f}\n")
        fp.write(f"\n{'='*60}\n")


def load_linear_artifacts(model_name: str):
    output_dir = linear_model_dir(model_name)
    with open(os.path.join(output_dir, "model.pkl"), "rb") as fp:
        model = pickle.load(fp)
    with open(os.path.join(output_dir, "scaler_X.pkl"), "rb") as fp:
        scaler_X = pickle.load(fp)
    with open(os.path.join(output_dir, "scaler_Y.pkl"), "rb") as fp:
        scaler_Y = pickle.load(fp)
    with open(os.path.join(output_dir, "metadata.json"), "r", encoding="utf-8") as fp:
        metadata = json.load(fp)
    return model, scaler_X, scaler_Y, metadata


def predict_linear_window(model, scaler_X, scaler_Y, df_input_window, window_size: int):
    x_raw = df_input_window[INPUT_COLS].astype(np.float32).values
    x_scaled = scaler_X.transform(x_raw)
    x_flat = x_scaled.reshape(1, window_size * len(INPUT_COLS))
    y_pred_scaled = model.predict(x_flat)
    y_pred = scaler_Y.inverse_transform(y_pred_scaled)
    return y_pred[0]


def run_linear_training(cycle_name: str, window_size: int = WINDOW_SIZE, experiment_tag: str = None):
    cycle_name = cycle_name.upper()
    csv_path = os.path.join(DATA_DIR, f"DATA_Cycle{cycle_name}_EMS.csv")
    suffix_parts = []
    if experiment_tag:
        suffix_parts.append(str(experiment_tag).strip().replace(" ", "_"))
    elif window_size != WINDOW_SIZE:
        suffix_parts.append(f"W{window_size}")
    model_suffix = f"_{'_'.join(suffix_parts)}" if suffix_parts else ""
    model_name = f"{LINEAR_PREFIX}{cycle_name}{model_suffix}"
    output_dir = linear_model_dir(model_name)
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print("  ENTRENAMIENTO LINEAR REGRESSION - EMS PREDICCION")
    print("=" * 70)
    print(f"  Archivo CSV : {os.path.abspath(csv_path)}")
    print(f"  Modelo      : {model_name}")
    print(f"  Window size : {window_size}")
    print(f"  Output dir  : {os.path.abspath(output_dir)}")
    print("=" * 70)

    print_stage(model_name, 5, "Iniciando carga de datos")
    X_raw, Y_raw = load_data(csv_path)
    print_stage(model_name, 20, f"Datos cargados -> X: {X_raw.shape}, Y: {Y_raw.shape}")

    print_stage(model_name, 30, "Normalizando entradas y salidas")
    X_scaled, Y_scaled, scaler_X, scaler_Y = normalize_data(X_raw, Y_raw)
    print_stage(model_name, 40, "Normalizacion completada")

    print_stage(model_name, 50, f"Construyendo ventanas temporales de {window_size} pasos")
    X_seq, Y_seq = create_sequences(X_scaled, Y_scaled, window_size=window_size)
    print_stage(model_name, 60, f"Secuencias generadas -> X_seq: {X_seq.shape}, Y_seq: {Y_seq.shape}")

    (X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = temporal_split(X_seq, Y_seq)
    print_stage(
        model_name,
        70,
        f"Division temporal -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}",
    )

    print_stage(model_name, 78, "Aplanando ventanas para regresion lineal")
    X_train_flat = flatten_windows(X_train)
    X_test_flat = flatten_windows(X_test)
    print_stage(
        model_name,
        85,
        f"Matrices listas -> X_train_flat: {X_train_flat.shape}, X_test_flat: {X_test_flat.shape}",
    )

    model = build_linear_model()
    print_stage(model_name, 90, "Entrenando regresion lineal")
    start = time.time()
    model.fit(X_train_flat, Y_train)
    train_time_sec = time.time() - start
    print_stage(model_name, 96, f"Entrenamiento completado en {train_time_sec:.2f} s")

    print_stage(model_name, 97, "Generando predicciones sobre test")
    Y_pred_scaled = model.predict(X_test_flat)
    Y_test_real = scaler_Y.inverse_transform(Y_test)
    Y_pred_real = scaler_Y.inverse_transform(Y_pred_scaled)

    metrics_dict = {}
    for idx, name in enumerate(OUTPUT_NAMES):
        metrics_dict[name] = {
            "RMSE": float(np.sqrt(mean_squared_error(Y_test_real[:, idx], Y_pred_real[:, idx]))),
            "R2": float(r2_score(Y_test_real[:, idx], Y_pred_real[:, idx])),
        }

    report_data = {
        "family": "LINEAR",
        "cycle": cycle_name,
        "model_name": model_name,
        "window_size": int(window_size),
        "experiment_tag": experiment_tag,
        "train_time_sec": float(train_time_sec),
        "samples": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "metrics": metrics_dict,
    }

    save_linear_artifacts(model, scaler_X, scaler_Y, output_dir)
    save_linear_metadata(
        output_dir,
        {
            "model_name": model_name,
            "family": "LINEAR",
            "cycle": cycle_name,
            "window_size": int(window_size),
            "input_cols": list(INPUT_COLS),
            "output_names": list(OUTPUT_NAMES),
        },
    )
    save_linear_report(output_dir, report_data)
    print_stage(model_name, 100, f"Reporte guardado en: {os.path.abspath(output_dir)}")
    return report_data
