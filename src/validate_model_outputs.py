"""
Valida un modelo EMS comparando sus salidas predichas contra salidas reales.

Modos de uso:
    1. Automatico con una ventana aleatoria de 20 pasos:
       python src/validate_model_outputs.py LSTM US06

    2. Automatico con multiples ventanas aleatorias:
       python src/validate_model_outputs.py LSTM US06 --samples 50

    3. Manual indicando archivos:
       python src/validate_model_outputs.py LSTM US06 Entradas/Cycle(US06)_20steps_inputs.csv Entradas/Cycle(US06)_20steps_inputs_outputs.csv
"""

import argparse
import json
import os
import random
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ems_core import (
    DATA_DIR,
    INPUT_COLS,
    MODEL_FAMILIES,
    OUTPUT_NAMES,
    ROOT_DIR,
    WINDOW_SIZE,
    load_model_artifacts,
    resolve_model_name,
)
from results_paths import sanitize_fragment, stable_file_path


def build_output_paths(model_name: str, suffix: str):
    safe_suffix = sanitize_fragment(suffix)
    comparison_csv = stable_file_path(f"{model_name}_{safe_suffix}_comparacion", ".csv")
    report_json = stable_file_path(f"{model_name}_{safe_suffix}_validacion", ".json")
    return comparison_csv, report_json


def build_batch_output_paths(model_name: str, cycle_name: str, samples: int):
    prefix = f"{model_name}_{cycle_name}_batch"
    summary_csv = stable_file_path(f"{prefix}_resumen", ".csv")
    summary_json = stable_file_path(f"{prefix}_resumen", ".json")
    return summary_csv, summary_json


def load_validation_data(input_csv: str, full_csv: str):
    df_input = pd.read_csv(input_csv, low_memory=False)
    df_full = pd.read_csv(full_csv, low_memory=False)

    missing_input = [c for c in INPUT_COLS if c not in df_input.columns]
    missing_full = [c for c in INPUT_COLS + OUTPUT_NAMES if c not in df_full.columns]
    if missing_input:
        raise ValueError(f"Faltan columnas en el archivo de entradas: {missing_input}")
    if missing_full:
        raise ValueError(f"Faltan columnas en el archivo completo: {missing_full}")
    if len(df_input) != len(df_full):
        raise ValueError(
            f"Los archivos no tienen la misma cantidad de filas. "
            f"Entradas={len(df_input)}, completo={len(df_full)}"
        )
    if len(df_input) < WINDOW_SIZE:
        raise ValueError(f"Se requieren al menos {WINDOW_SIZE} filas para validar.")

    return df_input, df_full


def get_cycle_source_frames(cycle_name: str):
    cycle_name = cycle_name.upper()
    input_source = os.path.join(ROOT_DIR, "Entradas", f"Cycle({cycle_name})_inputs.csv")
    full_source = os.path.join(DATA_DIR, f"DATA_Cycle{cycle_name}_EMS.csv")

    if not os.path.isfile(input_source):
        raise FileNotFoundError(f"No existe el archivo base de entradas: {input_source}")
    if not os.path.isfile(full_source):
        raise FileNotFoundError(f"No existe el archivo base completo: {full_source}")

    df_input = pd.read_csv(input_source, low_memory=False)
    df_full = pd.read_csv(full_source, low_memory=False)

    if len(df_input) != len(df_full):
        raise ValueError(
            f"Los archivos base no tienen la misma cantidad de filas. "
            f"Entradas={len(df_input)}, completo={len(df_full)}"
        )
    if len(df_input) < WINDOW_SIZE:
        raise ValueError(f"El ciclo {cycle_name} no tiene suficientes filas para una ventana de {WINDOW_SIZE}.")

    return df_input, df_full


def infer_cycle_name(model_name: str, metadata: dict = None):
    if metadata and metadata.get("cycle"):
        return str(metadata["cycle"]).upper()

    for family_name, cfg in MODEL_FAMILIES.items():
        prefix = cfg["prefix"]
        if model_name.startswith(prefix):
            remainder = model_name[len(prefix):]
            return remainder.split("_")[0].upper()
    return model_name.upper()


def build_window_info(cycle_name: str, df_input: pd.DataFrame, df_full: pd.DataFrame, start_idx: int, window_size: int = WINDOW_SIZE, seed: int = None):
    end_idx = start_idx + window_size
    df_input_window = df_input.iloc[start_idx:end_idx].copy()
    df_full_window = df_full.iloc[start_idx:end_idx].copy()

    time_start = df_full_window["Time_s"].iloc[0] if "Time_s" in df_full_window.columns else None
    time_end = df_full_window["Time_s"].iloc[-1] if "Time_s" in df_full_window.columns else None

    return {
        "cycle_name": cycle_name.upper(),
        "df_input_window": df_input_window,
        "df_full_window": df_full_window,
        "start_idx": int(start_idx),
        "end_idx": int(end_idx - 1),
        "time_start": None if time_start is None else float(time_start),
        "time_end": None if time_end is None else float(time_end),
        "seed": seed,
        "window_size": int(window_size),
    }


def create_windows_from_inputs(x_scaled: np.ndarray, window_size: int = WINDOW_SIZE):
    windows = []
    for i in range(window_size, len(x_scaled) + 1):
        windows.append(x_scaled[i - window_size:i])
    return np.array(windows, dtype=np.float32)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    metrics = {}
    for i, output_name in enumerate(OUTPUT_NAMES):
        true_col = y_true[:, i]
        pred_col = y_pred[:, i]
        abs_err = np.abs(pred_col - true_col)
        item = {
            "MAE": float(mean_absolute_error(true_col, pred_col)),
            "RMSE": float(np.sqrt(mean_squared_error(true_col, pred_col))),
            "MaxAbsError": float(np.max(abs_err)),
            "MeanAbsError": float(np.mean(abs_err)),
        }
        item["R2"] = float(r2_score(true_col, pred_col)) if len(true_col) > 1 else None
        metrics[output_name] = item
    return metrics


def classify_output_quality(metric_item: dict):
    r2 = metric_item.get("R2")
    mae = metric_item.get("MAE")
    rmse = metric_item.get("RMSE")

    if r2 is not None:
        if r2 >= 0.95:
            return "bueno"
        if r2 >= 0.80:
            return "aceptable"
        return "malo"

    if mae is not None and rmse is not None:
        if mae <= 1.0 and rmse <= 2.0:
            return "bueno"
        if mae <= 5.0 and rmse <= 10.0:
            return "aceptable"
    return "malo"


def classify_overall_quality(metrics: dict):
    labels = [classify_output_quality(item) for item in metrics.values()]
    if labels and all(label == "bueno" for label in labels):
        return "bueno"
    if any(label == "malo" for label in labels):
        return "malo"
    return "aceptable"


def evaluate_window_data(model_name: str, df_input: pd.DataFrame, df_full: pd.DataFrame, model, scaler_X, scaler_Y, window_size: int = WINDOW_SIZE):
    missing_input = [c for c in INPUT_COLS if c not in df_input.columns]
    missing_full = [c for c in INPUT_COLS + OUTPUT_NAMES if c not in df_full.columns]
    if missing_input:
        raise ValueError(f"Faltan columnas en el archivo de entradas: {missing_input}")
    if missing_full:
        raise ValueError(f"Faltan columnas en el archivo completo: {missing_full}")
    if len(df_input) != len(df_full):
        raise ValueError(
            f"Los datos de entrada y salida no tienen la misma cantidad de filas. "
            f"Entradas={len(df_input)}, completo={len(df_full)}"
        )
    if len(df_input) < window_size:
        raise ValueError(f"Se requieren al menos {window_size} filas para validar.")

    x_raw = df_input[INPUT_COLS].astype(np.float32).values
    x_scaled = scaler_X.transform(x_raw)
    windows = create_windows_from_inputs(x_scaled, window_size=window_size)
    if len(windows) == 0:
        raise ValueError("No se pudieron construir ventanas de validacion.")

    y_pred_scaled = model.predict(windows, batch_size=512, verbose=0)
    y_pred = scaler_Y.inverse_transform(y_pred_scaled)

    aligned_start = window_size - 1
    aligned_end = aligned_start + len(y_pred)
    y_true = df_full[OUTPUT_NAMES].iloc[aligned_start:aligned_end].values.astype(np.float32)

    comparison_df = df_full.iloc[aligned_start:aligned_end].copy()
    comparison_df["Pred_Motor_Torque_Nm"] = y_pred[:, 0]
    comparison_df["Pred_Fuel_Cell_Output_Current_A"] = y_pred[:, 1]
    comparison_df["AbsErr_Motor_Torque_Nm"] = np.abs(comparison_df["Pred_Motor_Torque_Nm"] - comparison_df["Motor_Torque_Nm"])
    comparison_df["AbsErr_Fuel_Cell_Output_Current_A"] = np.abs(
        comparison_df["Pred_Fuel_Cell_Output_Current_A"] - comparison_df["Fuel_Cell_Output_Current_A"]
    )

    metrics = compute_metrics(y_true, y_pred)
    for output_name, vals in metrics.items():
        vals["Quality"] = classify_output_quality(vals)
    overall_quality = classify_overall_quality(metrics)

    return {
        "model_name": model_name,
        "comparison_df": comparison_df,
        "metrics": metrics,
        "overall_quality": overall_quality,
        "evaluated_rows": int(len(comparison_df)),
    }


def validate_model_outputs(model_ref: str, input_csv: str = None, full_csv: str = None, family: str = None, seed: int = None):
    model_name, err = resolve_model_name(model_ref, family)
    if err:
        raise ValueError(err)
    model, scaler_X, scaler_Y, metadata = load_model_artifacts(model_name)
    window_size = int(metadata.get("window_size", WINDOW_SIZE))

    auto_window_info = None
    if input_csv is None or full_csv is None:
        cycle_name = infer_cycle_name(model_name, metadata)
        df_cycle_input, df_cycle_full = get_cycle_source_frames(cycle_name)
        rng = random.Random(seed)
        start_idx = rng.randint(0, len(df_cycle_input) - window_size)
        auto_window_info = build_window_info(cycle_name, df_cycle_input, df_cycle_full, start_idx, window_size=window_size, seed=seed)
        df_input = auto_window_info["df_input_window"]
        df_full = auto_window_info["df_full_window"]
        comparison_csv, report_json = build_output_paths(model_name, f"{cycle_name}_rand_{start_idx}")
        input_label = f"AUTO:{cycle_name}"
        full_label = f"AUTO:{cycle_name}"
    else:
        if not os.path.isfile(input_csv):
            raise FileNotFoundError(f"No existe el archivo de entradas: {input_csv}")
        if not os.path.isfile(full_csv):
            raise FileNotFoundError(f"No existe el archivo completo: {full_csv}")
        df_input, df_full = load_validation_data(input_csv, full_csv)
        comparison_csv, report_json = build_output_paths(model_name, os.path.splitext(os.path.basename(input_csv))[0])
        input_label = os.path.abspath(input_csv)
        full_label = os.path.abspath(full_csv)

    evaluation = evaluate_window_data(model_name, df_input, df_full, model, scaler_X, scaler_Y, window_size=window_size)
    evaluation["comparison_df"].to_csv(comparison_csv, index=False)

    report = {
        "model_name": model_name,
        "input_csv": input_label,
        "full_csv": full_label,
        "window_size": window_size,
        "evaluated_rows": evaluation["evaluated_rows"],
        "alignment_note": "La primera prediccion se alinea con la fila window_size-1 para mantener consistencia con el flujo actual del chatbot.",
        "overall_quality": evaluation["overall_quality"],
        "metrics": evaluation["metrics"],
        "comparison_csv": os.path.abspath(comparison_csv),
    }
    if auto_window_info is not None:
        report["random_window"] = {
            "start_idx": auto_window_info["start_idx"],
            "end_idx": auto_window_info["end_idx"],
            "time_start": auto_window_info["time_start"],
            "time_end": auto_window_info["time_end"],
            "seed": auto_window_info["seed"],
        }

    with open(report_json, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, ensure_ascii=False)

    print("=" * 70)
    print("VALIDACION DE MODELO EMS")
    print("=" * 70)
    print(f"Carpeta del dia     : {os.path.dirname(comparison_csv)}")
    print(f"Modelo             : {model_name}")
    print(f"Archivo entradas   : {input_label}")
    print(f"Archivo completo   : {full_label}")
    print(f"Filas evaluadas    : {evaluation['evaluated_rows']}")
    if auto_window_info is not None:
        print(f"Ventana aleatoria  : indices {auto_window_info['start_idx']} a {auto_window_info['end_idx']}")
        if auto_window_info["time_start"] is not None:
            print(f"Tiempo usado       : {auto_window_info['time_start']:.6f}s a {auto_window_info['time_end']:.6f}s")
    print(f"CSV comparacion    : {comparison_csv}")
    print(f"Reporte JSON       : {report_json}")
    print(f"Calificacion final : {evaluation['overall_quality'].upper()}")
    print("-" * 70)
    for output_name, vals in evaluation["metrics"].items():
        print(output_name)
        print(f"  MAE         = {vals['MAE']:.6f}")
        print(f"  RMSE        = {vals['RMSE']:.6f}")
        print(f"  MaxAbsError = {vals['MaxAbsError']:.6f}")
        if vals["R2"] is None:
            print("  R2          = N/A (se requiere mas de una muestra)")
        else:
            print(f"  R2          = {vals['R2']:.6f}")
        print(f"  Calidad     = {vals['Quality'].upper()}")
    print("=" * 70)

    return report


def validate_model_outputs_batch(model_ref: str, family: str, cycle_name: str, samples: int, seed: int = None):
    model_name, err = resolve_model_name(model_ref, family)
    if err:
        raise ValueError(err)

    model, scaler_X, scaler_Y, metadata = load_model_artifacts(model_name)
    window_size = int(metadata.get("window_size", WINDOW_SIZE))
    resolved_cycle_name = infer_cycle_name(model_name, metadata)
    df_input, df_full = get_cycle_source_frames(resolved_cycle_name)

    max_start = len(df_input) - window_size
    total_possible = max_start + 1
    sample_count = min(samples, total_possible)
    rng = random.Random(seed)
    start_indices = rng.sample(range(total_possible), sample_count)

    rows = []
    for idx, start_idx in enumerate(start_indices, start=1):
        window_info = build_window_info(resolved_cycle_name, df_input, df_full, start_idx, window_size=window_size, seed=seed)
        evaluation = evaluate_window_data(
            model_name,
            window_info["df_input_window"],
            window_info["df_full_window"],
            model,
            scaler_X,
            scaler_Y,
            window_size=window_size,
        )

        row = {
            "sample_number": idx,
            "start_idx": window_info["start_idx"],
            "end_idx": window_info["end_idx"],
            "time_start": window_info["time_start"],
            "time_end": window_info["time_end"],
            "overall_quality": evaluation["overall_quality"],
        }
        for output_name in OUTPUT_NAMES:
            metric = evaluation["metrics"][output_name]
            prefix = output_name.replace("Fuel_Cell_Output_Current_A", "FuelCellCurrent").replace("Motor_Torque_Nm", "MotorTorque")
            row[f"{prefix}_MAE"] = metric["MAE"]
            row[f"{prefix}_RMSE"] = metric["RMSE"]
            row[f"{prefix}_MaxAbsError"] = metric["MaxAbsError"]
            row[f"{prefix}_R2"] = metric["R2"]
            row[f"{prefix}_Quality"] = metric["Quality"]
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_csv, summary_json = build_batch_output_paths(model_name, resolved_cycle_name, sample_count)
    summary_df.to_csv(summary_csv, index=False)

    quality_counts = summary_df["overall_quality"].value_counts().to_dict()
    aggregate_metrics = {}
    for output_name in OUTPUT_NAMES:
        prefix = output_name.replace("Fuel_Cell_Output_Current_A", "FuelCellCurrent").replace("Motor_Torque_Nm", "MotorTorque")
        r2_series = summary_df[f"{prefix}_R2"].dropna()
        aggregate_metrics[output_name] = {
            "MAE_mean": float(summary_df[f"{prefix}_MAE"].mean()),
            "RMSE_mean": float(summary_df[f"{prefix}_RMSE"].mean()),
            "MaxAbsError_max": float(summary_df[f"{prefix}_MaxAbsError"].max()),
            "R2_mean": None if r2_series.empty else float(r2_series.mean()),
            "R2_min": None if r2_series.empty else float(r2_series.min()),
        }

    overall_quality = "bueno"
    if quality_counts.get("malo", 0) > 0:
        overall_quality = "malo"
    elif quality_counts.get("aceptable", 0) > 0:
        overall_quality = "aceptable"

    summary_report = {
        "model_name": model_name,
        "cycle_name": resolved_cycle_name,
        "samples_requested": samples,
        "samples_evaluated": sample_count,
        "seed": seed,
        "overall_quality": overall_quality,
        "quality_counts": quality_counts,
        "aggregate_metrics": aggregate_metrics,
        "summary_csv": os.path.abspath(summary_csv),
        "windows": [
            {
                "sample_number": row["sample_number"],
                "start_idx": row["start_idx"],
                "end_idx": row["end_idx"],
                "time_start": row["time_start"],
                "time_end": row["time_end"],
                "overall_quality": row["overall_quality"],
            }
            for row in rows
        ],
    }

    with open(summary_json, "w", encoding="utf-8") as fp:
        json.dump(summary_report, fp, indent=2, ensure_ascii=False)

    print("=" * 78)
    print("RESUMEN DE VALIDACION MULTIPLE")
    print("=" * 78)
    print(f"Carpeta del dia     : {os.path.dirname(summary_csv)}")
    print(f"Modelo             : {model_name}")
    print(f"Ciclo              : {resolved_cycle_name}")
    print(f"Muestras evaluadas : {sample_count}")
    print(f"Calificacion final : {overall_quality.upper()}")
    print(f"Resumen CSV        : {summary_csv}")
    print(f"Resumen JSON       : {summary_json}")
    print("-" * 78)
    print(f"Buenas             : {quality_counts.get('bueno', 0)}")
    print(f"Aceptables         : {quality_counts.get('aceptable', 0)}")
    print(f"Malas              : {quality_counts.get('malo', 0)}")
    print("-" * 78)
    for output_name, vals in aggregate_metrics.items():
        print(output_name)
        print(f"  MAE promedio     = {vals['MAE_mean']:.6f}")
        print(f"  RMSE promedio    = {vals['RMSE_mean']:.6f}")
        print(f"  MaxAbsError max  = {vals['MaxAbsError_max']:.6f}")
        if vals["R2_mean"] is None:
            print("  R2 promedio      = N/A")
        else:
            print(f"  R2 promedio      = {vals['R2_mean']:.6f}")
            print(f"  R2 minimo        = {vals['R2_min']:.6f}")
    print("=" * 78)

    return summary_report


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Valida modelos EMS contra salidas reales.")
    parser.add_argument("family", help="Familia del modelo: LSTM, GRU o TCN")
    parser.add_argument("model_or_cycle", help="Modelo completo o ciclo, por ejemplo US06")
    parser.add_argument("input_csv", nargs="?", help="CSV de entradas para validacion manual")
    parser.add_argument("full_csv", nargs="?", help="CSV completo con entradas y salidas reales")
    parser.add_argument("--samples", type=int, default=1, help="Numero de ventanas aleatorias a evaluar en modo automatico")
    parser.add_argument("--seed", type=int, default=None, help="Semilla opcional para repetir la seleccion aleatoria")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    family = args.family.upper()
    model_ref = args.model_or_cycle

    if args.input_csv and args.full_csv:
        validate_model_outputs(model_ref, args.input_csv, args.full_csv, family, seed=args.seed)
    elif args.samples > 1:
        validate_model_outputs_batch(model_ref, family, model_ref, args.samples, seed=args.seed)
    else:
        validate_model_outputs(model_ref, family=family, seed=args.seed)
