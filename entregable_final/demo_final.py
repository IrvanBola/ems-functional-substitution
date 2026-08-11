"""
Demo final del entregable.

Flujo:
1. Recibe un ciclo/modelo y opcionalmente un CSV de entradas del EMS.
2. Carga el modelo elegido.
3. Predice las salidas del EMS.
4. Si se proporciona el CSV completo real, compara contra MATLAB/EMS.
5. Guarda todo dentro de una carpeta de evidencia con timestamp.

Uso:
    python entregable_final/demo_final.py TCN ECE15
    python entregable_final/demo_final.py TCN TODOS
    python entregable_final/demo_final.py TCN US06 "Entradas/Cycle(US06)_20steps_inputs.csv" "Entradas/Cycle(US06)_20steps_inputs_outputs.csv"
    python entregable_final/demo_final.py TCN TCN_EMS_ECE15 "Entradas/Cycle(ECE15)_20steps_inputs.csv" "Entradas/Cycle(ECE15)_20steps_inputs_outputs.csv"
"""

import argparse
import csv
import json
import os
import shutil
import sys
from datetime import datetime


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
SRC_DIR = os.path.join(ROOT_DIR, "src")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from results_paths import RESULTS_DIR_ENV  
from regenerate_model_plots import regenerate_model_plots  
from run_tcn_evidence_snapshot import run_tcn_evidence_snapshot  
from validate_model_outputs import validate_model_outputs  

DEFAULT_CYCLES = ["ECE15", "HWFET", "SC03", "US06"]


def timestamp_stamp():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def build_demo_output_dir():
    stamp = timestamp_stamp()
    output_dir = os.path.join(CURRENT_DIR, "evidencias", f"prueba_{stamp}")
    os.makedirs(output_dir, exist_ok=True)
    return output_dir, stamp


def write_demo_summary(output_dir: str, stamp: str, report: dict):
    summary_json = os.path.join(output_dir, f"resultado_prueba_{stamp}.json")
    summary_txt = os.path.join(output_dir, f"resultado_prueba_{stamp}.txt")

    with open(summary_json, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, ensure_ascii=False)

    with open(summary_txt, "w", encoding="utf-8") as fp:
        fp.write("RESULTADO DE PRUEBA DEL ENTREGABLE FINAL\n")
        fp.write("=" * 80 + "\n")
        fp.write(f"Timestamp              : {stamp}\n")
        fp.write(f"Modelo                 : {report['model_name']}\n")
        fp.write(f"Carpeta evidencia      : {report['output_dir']}\n")
        fp.write(f"Archivo entradas       : {report['input_csv']}\n")
        fp.write(f"Archivo real completo  : {report['full_csv']}\n")
        fp.write(f"Filas evaluadas        : {report['evaluated_rows']}\n")
        fp.write(f"Calificacion final     : {report['overall_quality'].upper()}\n")
        fp.write(f"CSV comparacion        : {report['comparison_csv']}\n")
        fp.write("-" * 80 + "\n")
        fp.write("Metricas por salida:\n")
        for output_name, vals in report["metrics"].items():
            fp.write(f"{output_name}\n")
            fp.write(f"  MAE         = {vals['MAE']:.6f}\n")
            fp.write(f"  RMSE        = {vals['RMSE']:.6f}\n")
            fp.write(f"  MaxAbsError = {vals['MaxAbsError']:.6f}\n")
            if vals["R2"] is None:
                fp.write("  R2          = N/A\n")
            else:
                fp.write(f"  R2          = {vals['R2']:.6f}\n")
            fp.write(f"  Calidad     = {vals['Quality'].upper()}\n")

    return summary_json, summary_txt


def safe_copy(src_path: str, dst_path: str):
    if not src_path or not os.path.isfile(src_path):
        return False
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    shutil.copy2(src_path, dst_path)
    return True


def verdict_for_cycle(cycle_name: str, cycle_summary: dict, pct_cycle: dict):
    pct_bad = float(cycle_summary["quality_percentages"]["malo"])
    nrmse_torque = float(pct_cycle["outputs"]["Motor_Torque_Nm"]["NRMSE_pct_of_range"])
    nrmse_fc = float(pct_cycle["outputs"]["Fuel_Cell_Output_Current_A"]["NRMSE_pct_of_range"])
    max_nrmse = max(nrmse_torque, nrmse_fc)

    if pct_bad == 0.0 and max_nrmse <= 0.25:
        return "SUSTITUCION MUY FUERTE", "SI"
    if pct_bad <= 0.05 and max_nrmse <= 0.35:
        return "SUSTITUCION FUERTE", "SI"
    if pct_bad <= 0.15 and max_nrmse <= 1.0:
        return "SUSTITUCION ACEPTABLE", "PARCIAL"
    return "SUSTITUCION INSUFICIENTE", "NO"


def build_global_rows(report: dict):
    rows = []
    analysis = report["analysis_report"]["cycle_summaries"]
    percentages = report["percentages_report"]["cycles"]
    practice = report["practice_reports"]

    for cycle_name in report["cycles"]:
        cycle_summary = analysis[cycle_name]
        pct_cycle = percentages[cycle_name]
        practice_tcn = practice[cycle_name]["families"]["TCN"]
        verdict, replacement = verdict_for_cycle(cycle_name, cycle_summary, pct_cycle)
        rows.append(
            {
                "cycle_name": cycle_name,
                "verdict": verdict,
                "replacement_today": replacement,
                "practice_quality_counts": json.dumps(practice_tcn["quality_counts"], ensure_ascii=False),
                "comparison_bad_pct": float(cycle_summary["quality_percentages"]["malo"]) * 100.0,
                "comparison_combined_rmse": float(cycle_summary["aggregate_metrics"]["combined"]["RMSE_mean"]),
                "nrmse_torque_pct": float(pct_cycle["outputs"]["Motor_Torque_Nm"]["NRMSE_pct_of_range"]),
                "nrmse_fuel_cell_pct": float(pct_cycle["outputs"]["Fuel_Cell_Output_Current_A"]["NRMSE_pct_of_range"]),
                "practice_abs_err_torque": float(practice_tcn["mean_abs_errors"]["Motor_Torque_Nm"]),
                "practice_abs_err_fuel_cell": float(practice_tcn["mean_abs_errors"]["Fuel_Cell_Output_Current_A"]),
                "priority": cycle_summary["improvement_priority"],
            }
        )
    return rows


def write_global_summary_files(output_dir: str, report: dict):
    rows = build_global_rows(report)
    csv_path = os.path.join(output_dir, "tabla_final_resumen.csv")
    txt_path = os.path.join(output_dir, "tabla_final_resumen.txt")
    json_path = os.path.join(output_dir, "veredicto_por_ciclo.json")

    with open(csv_path, "w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump({"cycles": rows}, fp, indent=2, ensure_ascii=False)

    with open(txt_path, "w", encoding="utf-8") as fp:
        fp.write("TABLA FINAL RESUMEN DEL ENTREGABLE\n")
        fp.write("=" * 90 + "\n")
        for row in rows:
            fp.write(f"{row['cycle_name']}\n")
            fp.write(f"  Veredicto                  : {row['verdict']}\n")
            fp.write(f"  Sustitucion hoy            : {row['replacement_today']}\n")
            fp.write(f"  Calidad practica           : {row['practice_quality_counts']}\n")
            fp.write(f"  % ventanas malas           : {row['comparison_bad_pct']:.2f}%\n")
            fp.write(f"  RMSE combinado promedio    : {row['comparison_combined_rmse']:.6f}\n")
            fp.write(f"  NRMSE torque               : {row['nrmse_torque_pct']:.4f}%\n")
            fp.write(f"  NRMSE fuel cell            : {row['nrmse_fuel_cell_pct']:.4f}%\n")
            fp.write(f"  Prioridad de mejora        : {row['priority'].upper()}\n")
            fp.write("-" * 90 + "\n")

    return rows, csv_path, txt_path, json_path


def write_global_conclusion(output_dir: str, report: dict, rows):
    path = os.path.join(output_dir, "conclusion_global.txt")
    strongest = [row["cycle_name"] for row in rows if row["replacement_today"] == "SI"]
    partial = [row["cycle_name"] for row in rows if row["replacement_today"] == "PARCIAL"]
    weak = [row["cycle_name"] for row in rows if row["replacement_today"] == "NO"]
    main_focus = report["analysis_report"]["recommendation"]["main_focus_cycle"]
    best_current = report["analysis_report"]["recommendation"]["best_current_cycle"]

    with open(path, "w", encoding="utf-8") as fp:
        fp.write("CONCLUSION GLOBAL DEL ENTREGABLE FINAL\n")
        fp.write("=" * 90 + "\n")
        fp.write(f"Mejor ciclo actual          : {best_current}\n")
        fp.write(f"Ciclo mas critico           : {main_focus}\n")
        fp.write(f"Ciclos fuertes              : {', '.join(strongest) if strongest else 'Ninguno'}\n")
        fp.write(f"Ciclos parciales            : {', '.join(partial) if partial else 'Ninguno'}\n")
        fp.write(f"Ciclos insuficientes        : {', '.join(weak) if weak else 'Ninguno'}\n")
        fp.write("-" * 90 + "\n")
        fp.write("Lectura final:\n")
        fp.write("El modelo TCN si puede reproducir con alta calidad ciertos ciclos del EMS,\n")
        fp.write("especialmente ECE15 y SC03. US06 muestra capacidad intermedia y HWFET sigue\n")
        fp.write("siendo el principal punto de mejora antes de defender una sustitucion total.\n")
    return path


def generate_cycle_graphics(output_dir: str, report: dict):
    graphics_root = os.path.join(output_dir, "graficas_automaticas")
    os.makedirs(graphics_root, exist_ok=True)
    generated = []

    for cycle_name in report["cycles"]:
        model_name = report["comparison_reports"][cycle_name]["families"]["TCN"]["model_name"]
        plot_report = regenerate_model_plots(model_name)
        cycle_dir = os.path.join(graphics_root, cycle_name)
        os.makedirs(cycle_dir, exist_ok=True)
        for file_name in plot_report["generated_files"]:
            src_path = os.path.join(plot_report["output_dir"], file_name)
            dst_path = os.path.join(cycle_dir, file_name)
            if safe_copy(src_path, dst_path):
                generated.append(dst_path)
    return graphics_root, generated


def create_filtered_package(output_dir: str, report: dict, extra_files):
    package_dir = os.path.join(output_dir, "paquete_final_filtrado")
    os.makedirs(package_dir, exist_ok=True)

    selected_files = [
        os.path.join(output_dir, "manifiesto_evidencia_tcn.txt"),
        os.path.join(output_dir, "conclusion_global.txt"),
        os.path.join(output_dir, "tabla_final_resumen.csv"),
        os.path.join(output_dir, "tabla_final_resumen.txt"),
        os.path.join(output_dir, "veredicto_por_ciclo.json"),
        os.path.join(output_dir, "analisis_fallos_TCN.json"),
        os.path.join(output_dir, "porcentajes_error_TCN.json"),
    ]

    for cycle_name in report["cycles"]:
        selected_files.extend(
            [
                os.path.join(output_dir, f"practica_validacion_{cycle_name}_resumen.json"),
                os.path.join(output_dir, f"comparacion_modelos_{cycle_name}.json"),
            ]
        )

    copied = []
    for src_path in selected_files:
        dst_path = os.path.join(package_dir, os.path.basename(src_path))
        if safe_copy(src_path, dst_path):
            copied.append(dst_path)

    graphics_root = os.path.join(output_dir, "graficas_automaticas")
    if os.path.isdir(graphics_root):
        dst_graphics = os.path.join(package_dir, "graficas_automaticas")
        if os.path.isdir(dst_graphics):
            shutil.rmtree(dst_graphics)
        shutil.copytree(graphics_root, dst_graphics)
        copied.append(dst_graphics)

    readme_path = os.path.join(package_dir, "LEEME_PAQUETE_FINAL.txt")
    with open(readme_path, "w", encoding="utf-8") as fp:
        fp.write("PAQUETE FINAL FILTRADO\n")
        fp.write("=" * 80 + "\n")
        fp.write("Esta carpeta contiene solo los archivos clave para mostrar el resultado final.\n")
        fp.write("Empieza por:\n")
        fp.write("- conclusion_global.txt\n")
        fp.write("- tabla_final_resumen.txt\n")
        fp.write("- veredicto_por_ciclo.json\n")
        fp.write("- graficas_automaticas/\n")
    copied.append(readme_path)
    copied.extend(extra_files)
    return package_dir, copied


def run_demo(family: str, model_ref: str, input_csv: str = None, full_csv: str = None, seed: int = None):
    output_dir, stamp = build_demo_output_dir()
    previous_env = os.environ.get(RESULTS_DIR_ENV)
    os.environ[RESULTS_DIR_ENV] = output_dir

    try:
        if input_csv and full_csv:
            report = validate_model_outputs(
                model_ref=model_ref,
                input_csv=input_csv,
                full_csv=full_csv,
                family=family,
                seed=seed,
            )
        else:
            report = validate_model_outputs(
                model_ref=model_ref,
                family=family,
                seed=seed,
            )
        report["timestamp"] = stamp
        report["output_dir"] = os.path.abspath(output_dir)
        summary_json, summary_txt = write_demo_summary(output_dir, stamp, report)

        print("=" * 84)
        print("DEMO FINAL GENERADA")
        print("=" * 84)
        print(f"Carpeta evidencia   : {output_dir}")
        print(f"Resumen JSON        : {summary_json}")
        print(f"Resumen TXT         : {summary_txt}")
        print("=" * 84)
        return report
    finally:
        if previous_env is None:
            os.environ.pop(RESULTS_DIR_ENV, None)
        else:
            os.environ[RESULTS_DIR_ENV] = previous_env


def run_demo_all(family: str, seed: int = None, samples: int = 50, practice_samples: int = 10, top: int = 15):
    family = family.upper()
    if family != "TCN":
        raise ValueError("El modo TODOS dentro de entregable_final por ahora solo esta disponible para TCN.")

    report = run_tcn_evidence_snapshot(
        cycles=DEFAULT_CYCLES,
        samples=samples,
        practice_samples=practice_samples,
        top=top,
        seed=seed if seed is not None else 42,
    )

    rows, summary_csv, summary_txt, verdict_json = write_global_summary_files(report["output_dir"], report)
    conclusion_txt = write_global_conclusion(report["output_dir"], report, rows)
    graphics_root, graphics_files = generate_cycle_graphics(report["output_dir"], report)
    package_dir, package_files = create_filtered_package(
        report["output_dir"],
        report,
        [summary_csv, summary_txt, verdict_json, conclusion_txt],
    )

    report["global_summary"] = {
        "summary_csv": os.path.abspath(summary_csv),
        "summary_txt": os.path.abspath(summary_txt),
        "verdict_json": os.path.abspath(verdict_json),
        "conclusion_txt": os.path.abspath(conclusion_txt),
        "graphics_root": os.path.abspath(graphics_root),
        "filtered_package_dir": os.path.abspath(package_dir),
    }

    print("=" * 84)
    print("DEMO FINAL COMPLETA")
    print("=" * 84)
    print(f"Carpeta evidencia   : {report['output_dir']}")
    print(f"Ciclos incluidos    : {', '.join(report['cycles'])}")
    print(f"Conclusion global   : {conclusion_txt}")
    print(f"Tabla final         : {summary_txt}")
    print(f"Graficas            : {graphics_root}")
    print(f"Paquete filtrado    : {package_dir}")
    print("=" * 84)
    return report


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Ejecuta la prueba final del entregable con evidencia por timestamp.")
    parser.add_argument("family", help="Familia del modelo: LSTM, GRU o TCN")
    parser.add_argument("model_or_cycle", help="Modelo completo, ciclo o TODOS")
    parser.add_argument("input_csv", nargs="?", help="CSV de entradas del EMS")
    parser.add_argument("full_csv", nargs="?", help="CSV completo con salidas reales para comparar")
    parser.add_argument("--seed", type=int, default=42, help="Semilla opcional para repetir la prueba automatica")
    parser.add_argument("--samples", type=int, default=50, help="Muestras por ciclo para el modo TODOS")
    parser.add_argument("--practice-samples", type=int, default=10, help="Muestras por ciclo para practica en modo TODOS")
    parser.add_argument("--top", type=int, default=15, help="Numero de peores ventanas para el modo TODOS")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    if args.model_or_cycle.upper() == "TODOS":
        run_demo_all(
            family=args.family.upper(),
            seed=args.seed,
            samples=args.samples,
            practice_samples=args.practice_samples,
            top=args.top,
        )
    else:
        run_demo(
            family=args.family.upper(),
            model_ref=args.model_or_cycle,
            input_csv=args.input_csv,
            full_csv=args.full_csv,
            seed=args.seed,
        )
