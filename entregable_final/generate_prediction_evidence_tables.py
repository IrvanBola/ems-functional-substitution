"""
Genera tablas claras para comparar:
1. las entradas usadas por cada mejor modelo
2. la salida real del CSV base
3. la salida predicha por el modelo
4. el error absoluto y porcentual

Uso recomendado:
    source /mnt/c/Users/Irvan/Desktop/EMS/activate_ems_wsl.sh
    python entregable_final/generate_prediction_evidence_tables.py

Opcional:
    python entregable_final/generate_prediction_evidence_tables.py --samples 50 --seed 42
    python entregable_final/generate_prediction_evidence_tables.py --validation-day 2026-08-05
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import date

import numpy as np
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from compare_hybrid_model import get_predicted_value_for_output, predict_window  # noqa: E402
from ems_core import INPUT_COLS, OUTPUT_NAMES, WINDOW_SIZE, load_model_artifacts  # noqa: E402
from generate_final_report_validation import BEST_MODELS, DEFAULT_HYBRID_JSON  # noqa: E402
from validate_model_outputs import (  # noqa: E402
    build_window_info,
    get_cycle_source_frames,
    infer_cycle_name,
    resolve_model_name,
)


def today_str() -> str:
    return date.today().isoformat()


def evidence_dir(day: str) -> str:
    path = os.path.join(ROOT_DIR, "entregable_final", f"evidencia_tablas_{day}")
    os.makedirs(path, exist_ok=True)
    return path


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def safe_pct_error(real_value: float, pred_value: float) -> float | None:
    denominator = abs(float(real_value))
    if denominator < 1e-9:
        return None
    return abs(float(pred_value) - float(real_value)) / denominator * 100.0


def validation_summary_json_path(model_name: str, cycle_name: str, day: str) -> str:
    return os.path.join(
        ROOT_DIR,
        "Entradas",
        "validaciones",
        day,
        f"{model_name}_{cycle_name}_batch_resumen.json",
    )


def windows_from_summary_or_seed(model_name: str, cycle_name: str, window_size: int, samples: int, seed: int, validation_day: str):
    summary_json = validation_summary_json_path(model_name, cycle_name, validation_day)
    if os.path.isfile(summary_json):
        summary = load_json(summary_json)
        return summary.get("windows", []), summary_json

    df_input, _ = get_cycle_source_frames(cycle_name)
    max_start = len(df_input) - window_size
    total_possible = max_start + 1
    sample_count = min(samples, total_possible)
    rng = random.Random(seed)
    start_indices = rng.sample(range(total_possible), sample_count)
    windows = []
    for idx, start_idx in enumerate(start_indices, start=1):
        windows.append(
            {
                "sample_number": idx,
                "start_idx": int(start_idx),
                "end_idx": int(start_idx + window_size - 1),
            }
        )
    return windows, None


def hybrid_windows_from_summary_or_seed(samples: int, seed: int, validation_day: str, hybrid_json_path: str):
    if os.path.isfile(hybrid_json_path):
        payload = load_json(hybrid_json_path)
        windows = payload.get("windows", [])
        if windows:
            return windows, hybrid_json_path

    cycle_name = "HWFET"
    torque_model = "TCN_EMS_HWFET_HWFET_K5"
    fuel_model = "TCN_EMS_HWFET_SO_FUEL_HWFET_FUEL_ONLY"

    _, _, _, torque_meta = load_model_artifacts(torque_model)
    _, _, _, fuel_meta = load_model_artifacts(fuel_model)
    max_window_size = max(
        int(torque_meta.get("window_size", WINDOW_SIZE)),
        int(fuel_meta.get("window_size", WINDOW_SIZE)),
    )

    df_input, _ = get_cycle_source_frames(cycle_name)
    max_start = len(df_input) - max_window_size
    total_possible = max_start + 1
    sample_count = min(samples, total_possible)
    rng = random.Random(seed)
    anchor_start_indices = rng.sample(range(total_possible), sample_count)

    windows = []
    for idx, anchor_start_idx in enumerate(anchor_start_indices, start=1):
        common_end_idx = anchor_start_idx + max_window_size - 1
        windows.append(
            {
                "sample_number": idx,
                "end_idx": int(common_end_idx),
            }
        )
    return windows, None


def build_single_cycle_tables(model_info: dict, samples: int, seed: int, validation_day: str):
    model_name = model_info["model_name"]
    family = model_info["family"]
    resolved_model_name, err = resolve_model_name(model_name, family)
    if err:
        raise ValueError(err)

    model, scaler_x, scaler_y, metadata = load_model_artifacts(resolved_model_name)
    cycle_name = infer_cycle_name(resolved_model_name, metadata)
    window_size = int(metadata.get("window_size", WINDOW_SIZE))
    df_input, df_full = get_cycle_source_frames(cycle_name)
    windows, source_json = windows_from_summary_or_seed(
        resolved_model_name,
        cycle_name,
        window_size,
        samples,
        seed,
        validation_day,
    )

    compact_rows = []
    detailed_rows = []

    for window in windows:
        sample_number = int(window["sample_number"])
        start_idx = int(window["start_idx"])
        window_info = build_window_info(cycle_name, df_input, df_full, start_idx, window_size=window_size, seed=seed)
        df_input_window = window_info["df_input_window"].copy().reset_index(drop=True)
        df_full_window = window_info["df_full_window"].copy().reset_index(drop=True)

        x_raw = df_input_window[INPUT_COLS].astype(np.float32).values
        x_scaled = scaler_x.transform(x_raw).reshape(1, window_size, len(INPUT_COLS))
        y_pred_scaled = model.predict(x_scaled, verbose=0)
        y_pred = scaler_y.inverse_transform(y_pred_scaled)[0]
        y_true = df_full_window[OUTPUT_NAMES].iloc[-1].astype(np.float32).values

        torque_real = float(y_true[0])
        torque_pred = float(y_pred[0])
        fuel_real = float(y_true[1])
        fuel_pred = float(y_pred[1])
        torque_abs = abs(torque_pred - torque_real)
        fuel_abs = abs(fuel_pred - fuel_real)
        torque_pct = safe_pct_error(torque_real, torque_pred)
        fuel_pct = safe_pct_error(fuel_real, fuel_pred)

        compact_rows.append(
            {
                "cycle": cycle_name,
                "model_name": resolved_model_name,
                "sample_number": sample_number,
                "window_size": window_size,
                "start_idx": window_info["start_idx"],
                "end_idx": window_info["end_idx"],
                "time_start": window_info["time_start"],
                "time_end": window_info["time_end"],
                "Motor_Torque_Real": torque_real,
                "Motor_Torque_Pred": torque_pred,
                "Motor_Torque_AbsErr": torque_abs,
                "Motor_Torque_PctErr": torque_pct,
                "Fuel_Cell_Real": fuel_real,
                "Fuel_Cell_Pred": fuel_pred,
                "Fuel_Cell_AbsErr": fuel_abs,
                "Fuel_Cell_PctErr": fuel_pct,
            }
        )

        for step_idx, (_, input_row) in enumerate(df_input_window.iterrows(), start=1):
            row = {
                "cycle": cycle_name,
                "model_name": resolved_model_name,
                "sample_number": sample_number,
                "step_in_window": step_idx,
                "is_final_prediction_step": 1 if step_idx == window_size else 0,
                "window_size": window_size,
                "start_idx": window_info["start_idx"],
                "end_idx": window_info["end_idx"],
                "time_start": window_info["time_start"],
                "time_end": window_info["time_end"],
            }
            for input_col in INPUT_COLS:
                row[input_col] = float(input_row[input_col])

            row["Motor_Torque_Real"] = torque_real
            row["Motor_Torque_Pred"] = torque_pred
            row["Motor_Torque_AbsErr"] = torque_abs
            row["Motor_Torque_PctErr"] = torque_pct
            row["Fuel_Cell_Real"] = fuel_real
            row["Fuel_Cell_Pred"] = fuel_pred
            row["Fuel_Cell_AbsErr"] = fuel_abs
            row["Fuel_Cell_PctErr"] = fuel_pct
            detailed_rows.append(row)

    return {
        "cycle": cycle_name,
        "model_name": resolved_model_name,
        "kind": "single",
        "compact_df": pd.DataFrame(compact_rows),
        "detailed_df": pd.DataFrame(detailed_rows),
        "source_json": source_json,
    }


def build_hybrid_cycle_tables(samples: int, seed: int, validation_day: str, hybrid_json_path: str):
    cycle_name = "HWFET"
    torque_model_name = "TCN_EMS_HWFET_HWFET_K5"
    fuel_model_name = "TCN_EMS_HWFET_SO_FUEL_HWFET_FUEL_ONLY"
    hybrid_name = f"HYBRID[{torque_model_name}:torque+{fuel_model_name}:fuel]"

    torque_model, torque_scaler_x, torque_scaler_y, torque_meta = load_model_artifacts(torque_model_name)
    fuel_model, fuel_scaler_x, fuel_scaler_y, fuel_meta = load_model_artifacts(fuel_model_name)

    torque_window_size = int(torque_meta.get("window_size", WINDOW_SIZE))
    fuel_window_size = int(fuel_meta.get("window_size", WINDOW_SIZE))
    max_window_size = max(torque_window_size, fuel_window_size)

    df_input, df_full = get_cycle_source_frames(cycle_name)
    windows, source_json = hybrid_windows_from_summary_or_seed(samples, seed, validation_day, hybrid_json_path)

    compact_rows = []
    detailed_rows = []

    for window in windows:
        sample_number = int(window["sample_number"])
        common_end_idx = int(window["end_idx"])
        torque_start_idx = common_end_idx - torque_window_size + 1
        fuel_start_idx = common_end_idx - fuel_window_size + 1
        common_start_idx = common_end_idx - max_window_size + 1

        common_window = build_window_info(
            cycle_name,
            df_input,
            df_full,
            common_start_idx,
            window_size=max_window_size,
            seed=seed,
        )
        torque_window = build_window_info(
            cycle_name,
            df_input,
            df_full,
            torque_start_idx,
            window_size=torque_window_size,
            seed=seed,
        )
        fuel_window = build_window_info(
            cycle_name,
            df_input,
            df_full,
            fuel_start_idx,
            window_size=fuel_window_size,
            seed=seed,
        )

        torque_pred_all = predict_window(
            torque_model,
            torque_scaler_x,
            torque_scaler_y,
            torque_window["df_input_window"],
        )
        fuel_pred_all = predict_window(
            fuel_model,
            fuel_scaler_x,
            fuel_scaler_y,
            fuel_window["df_input_window"],
        )

        torque_pred = get_predicted_value_for_output(
            torque_pred_all,
            {"output_names": torque_meta.get("output_names_override") or torque_meta.get("output_names")},
            "Motor_Torque_Nm",
        )
        fuel_pred = get_predicted_value_for_output(
            fuel_pred_all,
            {"output_names": fuel_meta.get("output_names_override") or fuel_meta.get("output_names")},
            "Fuel_Cell_Output_Current_A",
        )

        y_true = common_window["df_full_window"][OUTPUT_NAMES].iloc[-1].astype(np.float32).values
        torque_real = float(y_true[0])
        fuel_real = float(y_true[1])
        torque_abs = abs(torque_pred - torque_real)
        fuel_abs = abs(fuel_pred - fuel_real)
        torque_pct = safe_pct_error(torque_real, torque_pred)
        fuel_pct = safe_pct_error(fuel_real, fuel_pred)

        compact_rows.append(
            {
                "cycle": cycle_name,
                "model_name": hybrid_name,
                "sample_number": sample_number,
                "window_size": max_window_size,
                "start_idx": common_window["start_idx"],
                "end_idx": common_window["end_idx"],
                "time_start": common_window["time_start"],
                "time_end": common_window["time_end"],
                "Motor_Torque_Real": torque_real,
                "Motor_Torque_Pred": torque_pred,
                "Motor_Torque_AbsErr": torque_abs,
                "Motor_Torque_PctErr": torque_pct,
                "Fuel_Cell_Real": fuel_real,
                "Fuel_Cell_Pred": fuel_pred,
                "Fuel_Cell_AbsErr": fuel_abs,
                "Fuel_Cell_PctErr": fuel_pct,
            }
        )

        df_input_window = common_window["df_input_window"].copy().reset_index(drop=True)
        for step_idx, (_, input_row) in enumerate(df_input_window.iterrows(), start=1):
            row = {
                "cycle": cycle_name,
                "model_name": hybrid_name,
                "sample_number": sample_number,
                "step_in_window": step_idx,
                "is_final_prediction_step": 1 if step_idx == max_window_size else 0,
                "window_size": max_window_size,
                "start_idx": common_window["start_idx"],
                "end_idx": common_window["end_idx"],
                "time_start": common_window["time_start"],
                "time_end": common_window["time_end"],
            }
            for input_col in INPUT_COLS:
                row[input_col] = float(input_row[input_col])

            row["Motor_Torque_Real"] = torque_real
            row["Motor_Torque_Pred"] = torque_pred
            row["Motor_Torque_AbsErr"] = torque_abs
            row["Motor_Torque_PctErr"] = torque_pct
            row["Fuel_Cell_Real"] = fuel_real
            row["Fuel_Cell_Pred"] = fuel_pred
            row["Fuel_Cell_AbsErr"] = fuel_abs
            row["Fuel_Cell_PctErr"] = fuel_pct
            detailed_rows.append(row)

    return {
        "cycle": cycle_name,
        "model_name": hybrid_name,
        "kind": "hybrid",
        "compact_df": pd.DataFrame(compact_rows),
        "detailed_df": pd.DataFrame(detailed_rows),
        "source_json": source_json,
    }


def write_readme(output_dir: str, compact_df: pd.DataFrame, artifacts: list[dict], samples: int, seed: int, validation_day: str):
    txt_path = os.path.join(output_dir, "README_tablas_prediccion.txt")
    with open(txt_path, "w", encoding="utf-8") as fp:
        fp.write("TABLAS DE PREDICCION VS SALIDA REAL\n")
        fp.write("=" * 80 + "\n\n")
        fp.write("Objetivo:\n")
        fp.write("Dejar en tablas claras las entradas usadas, la salida real del CSV y la\n")
        fp.write("salida predicha por el mejor modelo actual de cada ciclo.\n\n")
        fp.write(f"Muestras por ciclo : {samples}\n")
        fp.write(f"Semilla            : {seed}\n")
        fp.write(f"Dia de validacion  : {validation_day}\n\n")
        fp.write("Archivos generados:\n")
        fp.write("- tabla_compacta_todos_los_ciclos.csv : una fila por ventana evaluada\n")
        fp.write("- <CICLO>_tabla_compacta.csv          : una fila por ventana del ciclo\n")
        fp.write("- <CICLO>_tabla_detallada.csv         : los 20 pasos de entrada de cada ventana\n\n")
        fp.write("Columnas clave:\n")
        fp.write("- Motor_Torque_Real / Fuel_Cell_Real : valor real del CSV original\n")
        fp.write("- Motor_Torque_Pred / Fuel_Cell_Pred : valor predicho por el modelo\n")
        fp.write("- AbsErr                             : error absoluto\n")
        fp.write("- PctErr                             : error porcentual directo sobre el valor real\n")
        fp.write("- is_final_prediction_step           : marca la fila final de la ventana de entrada\n\n")
        fp.write("Nota sobre el porcentaje de error:\n")
        fp.write("- se calcula como abs(pred-real)/abs(real)*100\n")
        fp.write("- si el valor real es practicamente 0, el porcentaje se deja vacio para evitar\n")
        fp.write("  porcentajes artificialmente enormes o indefinidos.\n\n")
        fp.write("Fuente de ventanas usadas:\n")
        for item in artifacts:
            source = item["source_json"] or f"reconstruidas por semilla {seed}"
            fp.write(f"- {item['cycle']}: {source}\n")
        fp.write("\n")
        fp.write("Promedio simple observado en esta evidencia:\n")
        for cycle_name in compact_df["cycle"].unique():
            df_cycle = compact_df[compact_df["cycle"] == cycle_name].copy()
            fp.write(f"- {cycle_name}:\n")
            fp.write(f"  torque pct medio = {df_cycle['Motor_Torque_PctErr'].dropna().mean():.4f}%\n")
            fp.write(f"  fuel pct medio   = {df_cycle['Fuel_Cell_PctErr'].dropna().mean():.4f}%\n")


def fmt_value(value, decimals: int = 4):
    if pd.isna(value):
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{decimals}f}"
    return str(value)


def build_html_table(df: pd.DataFrame, title: str, subtitle: str = "") -> str:
    headers = "".join(f"<th>{col}</th>" for col in df.columns)
    body_rows = []
    for _, row in df.iterrows():
        cells = "".join(f"<td>{fmt_value(row[col])}</td>" for col in df.columns)
        body_rows.append(f"<tr>{cells}</tr>")
    body = "\n".join(body_rows)

    subtitle_html = f"<p class='subtitle'>{subtitle}</p>" if subtitle else ""
    return f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <title>{title}</title>
  <style>
    body {{
      font-family: 'Segoe UI', Tahoma, sans-serif;
      margin: 24px;
      background: #f6f8fb;
      color: #1f2937;
    }}
    h1 {{
      margin-bottom: 8px;
      color: #0f172a;
    }}
    .subtitle {{
      margin-top: 0;
      margin-bottom: 18px;
      color: #475569;
    }}
    .table-wrap {{
      background: white;
      border-radius: 14px;
      padding: 16px;
      box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
      overflow-x: auto;
    }}
    table {{
      border-collapse: collapse;
      width: 100%;
      min-width: 1200px;
      font-size: 13px;
    }}
    th {{
      position: sticky;
      top: 0;
      background: #0f766e;
      color: white;
      text-align: left;
      padding: 10px 12px;
      border: 1px solid #d1d5db;
    }}
    td {{
      padding: 8px 12px;
      border: 1px solid #e5e7eb;
      white-space: nowrap;
    }}
    tr:nth-child(even) td {{
      background: #f8fafc;
    }}
    tr:hover td {{
      background: #ecfeff;
    }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  {subtitle_html}
  <div class="table-wrap">
    <table>
      <thead>
        <tr>{headers}</tr>
      </thead>
      <tbody>
        {body}
      </tbody>
    </table>
  </div>
</body>
</html>
"""


def write_html_table(path: str, df: pd.DataFrame, title: str, subtitle: str = ""):
    with open(path, "w", encoding="utf-8") as fp:
        fp.write(build_html_table(df, title, subtitle))


def parse_args(argv: list[str]):
    parser = argparse.ArgumentParser(description="Genera tablas de evidencia de prediccion vs salida real.")
    parser.add_argument("--samples", type=int, default=50, help="Numero de ventanas por ciclo")
    parser.add_argument("--seed", type=int, default=42, help="Semilla para reproducibilidad")
    parser.add_argument("--day", default=today_str(), help="Dia de salida YYYY-MM-DD")
    parser.add_argument(
        "--validation-day",
        default=today_str(),
        help="Dia de las validaciones oficiales ya generadas",
    )
    parser.add_argument(
        "--hybrid-json",
        default=DEFAULT_HYBRID_JSON,
        help="Ruta al JSON oficial del hibrido HWFET",
    )
    return parser.parse_args(argv)


def main(argv: list[str]):
    args = parse_args(argv)
    output_dir = evidence_dir(args.day)
    artifacts = []

    for model_info in BEST_MODELS:
        if model_info["kind"] == "hybrid":
            artifact = build_hybrid_cycle_tables(
                samples=args.samples,
                seed=args.seed,
                validation_day=args.validation_day,
                hybrid_json_path=os.path.abspath(args.hybrid_json),
            )
        else:
            artifact = build_single_cycle_tables(
                model_info=model_info,
                samples=args.samples,
                seed=args.seed,
                validation_day=args.validation_day,
            )
        artifacts.append(artifact)

    compact_all = pd.concat([item["compact_df"] for item in artifacts], ignore_index=True)
    detailed_all = pd.concat([item["detailed_df"] for item in artifacts], ignore_index=True)

    compact_all_path = os.path.join(output_dir, "tabla_compacta_todos_los_ciclos.csv")
    detailed_all_path = os.path.join(output_dir, "tabla_detallada_todos_los_ciclos.csv")
    compact_all_html_path = os.path.join(output_dir, "tabla_compacta_todos_los_ciclos.html")
    detailed_all_html_path = os.path.join(output_dir, "tabla_detallada_todos_los_ciclos.html")
    compact_all.to_csv(compact_all_path, index=False)
    detailed_all.to_csv(detailed_all_path, index=False)
    write_html_table(
        compact_all_html_path,
        compact_all,
        "Tabla compacta de predicciones de todos los ciclos",
        "Una fila por ventana evaluada. Aqui se compara salida real vs salida predicha.",
    )
    write_html_table(
        detailed_all_html_path,
        detailed_all,
        "Tabla detallada de predicciones de todos los ciclos",
        "Incluye los 20 pasos de entrada de cada ventana y la salida final real vs predicha.",
    )

    manifest = {
        "date": args.day,
        "validation_day": args.validation_day,
        "samples": args.samples,
        "seed": args.seed,
        "compact_all_csv": os.path.abspath(compact_all_path),
        "detailed_all_csv": os.path.abspath(detailed_all_path),
        "compact_all_html": os.path.abspath(compact_all_html_path),
        "detailed_all_html": os.path.abspath(detailed_all_html_path),
        "cycles": [],
    }

    for item in artifacts:
        cycle_compact_path = os.path.join(output_dir, f"{item['cycle']}_tabla_compacta.csv")
        cycle_detailed_path = os.path.join(output_dir, f"{item['cycle']}_tabla_detallada.csv")
        cycle_compact_html_path = os.path.join(output_dir, f"{item['cycle']}_tabla_compacta.html")
        cycle_detailed_html_path = os.path.join(output_dir, f"{item['cycle']}_tabla_detallada.html")
        item["compact_df"].to_csv(cycle_compact_path, index=False)
        item["detailed_df"].to_csv(cycle_detailed_path, index=False)
        write_html_table(
            cycle_compact_html_path,
            item["compact_df"],
            f"{item['cycle']} - tabla compacta",
            f"Modelo: {item['model_name']}. Una fila por ventana evaluada.",
        )
        write_html_table(
            cycle_detailed_html_path,
            item["detailed_df"],
            f"{item['cycle']} - tabla detallada",
            f"Modelo: {item['model_name']}. Incluye las entradas de cada ventana.",
        )

        manifest["cycles"].append(
            {
                "cycle": item["cycle"],
                "model_name": item["model_name"],
                "source_json": item["source_json"],
                "compact_csv": os.path.abspath(cycle_compact_path),
                "detailed_csv": os.path.abspath(cycle_detailed_path),
                "compact_html": os.path.abspath(cycle_compact_html_path),
                "detailed_html": os.path.abspath(cycle_detailed_html_path),
            }
        )

    manifest_path = os.path.join(output_dir, "manifest_tablas_prediccion.json")
    with open(manifest_path, "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2, ensure_ascii=False)

    write_readme(
        output_dir=output_dir,
        compact_df=compact_all,
        artifacts=artifacts,
        samples=args.samples,
        seed=args.seed,
        validation_day=args.validation_day,
    )

    print("=" * 100)
    print("EVIDENCIA DE PREDICCION VS SALIDA REAL")
    print("=" * 100)
    print(f"Carpeta salida : {output_dir}")
    print(f"Compacta total : {compact_all_path}")
    print(f"Detallada total: {detailed_all_path}")
    print(f"HTML compacta  : {compact_all_html_path}")
    print(f"HTML detallada : {detailed_all_html_path}")
    print(f"Manifest       : {manifest_path}")
    print("=" * 100)
    print("Modelos incluidos:")
    for item in artifacts:
        print(f"- {item['cycle']}: {item['model_name']}")
    print("=" * 100)


if __name__ == "__main__":
    main(sys.argv[1:])
