"""
Extrae una ventana temporal desde un punto dado y genera:

1. Un CSV solo con entradas para usar con el bot.
2. Un CSV con entradas y salidas reales para validacion manual.

Uso:
    python src/extract_20_steps.py US06
    python src/extract_20_steps.py US06 100.5
    python src/extract_20_steps.py HWFET 500 20
"""

import os
import sys
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
INPUT_DIR = os.path.join(ROOT_DIR, "Entradas")
DATA_DIR = os.path.join(ROOT_DIR, "Entradas y Salidas")
WINDOW_SIZE = 20

INPUT_COLS = [
    "Time_s",
    "Pedal_position",
    "Car_Speed",
    "Motor_Speed",
    "FC_Current_A",
    "FC_Voltage_V",
    "Batt_SOC",
    "Batt_Current_A",
    "Batt_Voltage_V",
]

FULL_COLS = INPUT_COLS + [
    "Motor_Torque_Nm",
    "Fuel_Cell_Output_Current_A",
]


def build_paths(cycle_name: str):
    input_file = os.path.join(INPUT_DIR, f"Cycle({cycle_name})_inputs.csv")
    full_file = os.path.join(DATA_DIR, f"DATA_Cycle{cycle_name}_EMS.csv")
    output_inputs = os.path.join(INPUT_DIR, f"Cycle({cycle_name})_20steps_inputs.csv")
    output_full = os.path.join(INPUT_DIR, f"Cycle({cycle_name})_20steps_inputs_outputs.csv")
    legacy_output = os.path.join(INPUT_DIR, f"Cycle({cycle_name})_20steps.csv")
    return input_file, full_file, output_inputs, output_full, legacy_output


def find_start_index(df: pd.DataFrame, target_time: float = None):
    if len(df) == 0:
        raise ValueError("El DataFrame esta vacio.")

    if target_time is None:
        idx = 0
        print("[INFO] Usando inicio del archivo (indice 0)")
    else:
        if "Time_s" not in df.columns:
            raise ValueError("El archivo no contiene la columna 'Time_s'.")
        idx = int((df["Time_s"] - target_time).abs().idxmin())
        found_time = df.loc[idx, "Time_s"]
        print(f"[INFO] Tiempo objetivo: {target_time}s")
        print(f"[INFO] Tiempo encontrado: {found_time}s (indice {idx})")
    return idx


def extract_20_steps(cycle_name: str, target_time: float = None, window_size: int = WINDOW_SIZE):
    """
    Genera dos archivos desde un ciclo:
    - entradas para el bot
    - entradas + salidas reales para comparacion
    """
    cycle_name = cycle_name.upper()
    input_file, full_file, output_inputs, output_full, legacy_output = build_paths(cycle_name)

    if not os.path.isfile(input_file):
        print(f"[ERROR] No existe archivo de entradas: {input_file}")
        return False
    if not os.path.isfile(full_file):
        print(f"[ERROR] No existe archivo de entradas y salidas: {full_file}")
        return False

    print(f"[INFO] Leyendo entradas: {input_file}")
    df_inputs = pd.read_csv(input_file, low_memory=False)
    print(f"[INFO] Leyendo entradas y salidas: {full_file}")
    df_full = pd.read_csv(full_file, low_memory=False)

    if len(df_inputs) < window_size or len(df_full) < window_size:
        print(f"[ERROR] Alguno de los CSV tiene menos de {window_size} filas.")
        return False

    idx = find_start_index(df_inputs, target_time)

    if idx + window_size > len(df_inputs) or idx + window_size > len(df_full):
        available = min(len(df_inputs), len(df_full)) - idx
        print(f"[ERROR] No hay suficientes filas desde indice {idx}. Disponibles: {available}")
        return False

    missing_inputs = [c for c in INPUT_COLS if c not in df_inputs.columns]
    missing_full = [c for c in FULL_COLS if c not in df_full.columns]
    if missing_inputs:
        print(f"[ERROR] Faltan columnas en el CSV de entradas: {missing_inputs}")
        return False
    if missing_full:
        print(f"[ERROR] Faltan columnas en el CSV completo: {missing_full}")
        return False

    df_inputs_window = df_inputs.iloc[idx:idx + window_size][INPUT_COLS].copy()
    df_full_window = df_full.iloc[idx:idx + window_size][FULL_COLS].copy()

    df_inputs_window.to_csv(output_inputs, index=False)
    df_full_window.to_csv(output_full, index=False)

    # Compatibilidad con el flujo anterior.
    df_inputs_window.to_csv(legacy_output, index=False)

    print(f"[OK] Archivo para bot guardado en: {output_inputs}")
    print(f"[OK] Archivo para validacion guardado en: {output_full}")
    print(f"[OK] Compatibilidad legacy guardada en: {legacy_output}")
    print(f"     Filas: {window_size} (indices {idx} a {idx + window_size - 1})")
    print("\nPrimeras 5 filas del archivo para bot:")
    print(df_inputs_window.head())
    print("\nPrimeras 5 filas del archivo completo:")
    print(df_full_window.head())
    return True


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python src/extract_20_steps.py [CICLO] [TIEMPO_OPCIONAL] [VENTANA_OPCIONAL]")
        print("Ejemplo: python src/extract_20_steps.py US06")
        print("         python src/extract_20_steps.py US06 100.5")
        print("         python src/extract_20_steps.py HWFET 500 20")
        sys.exit(1)

    cycle_name = sys.argv[1]
    target_time = float(sys.argv[2]) if len(sys.argv) > 2 else None
    window_size = int(sys.argv[3]) if len(sys.argv) > 3 else WINDOW_SIZE
    extract_20_steps(cycle_name, target_time, window_size)
