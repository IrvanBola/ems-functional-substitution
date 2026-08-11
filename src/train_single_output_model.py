"""
Entrena un modelo EMS para una sola salida.

Uso:
    python src/train_single_output_model.py TCN HWFET torque
    python src/train_single_output_model.py GRU HWFET fuel --tag HWFET_FUEL_ONLY
"""

import argparse
import copy
import json
import os
import sys

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

from ems_core import (
    DATA_DIR,
    INPUT_COLS,
    MODEL_FAMILIES,
    OUTPUT_NAMES,
    build_model,
    create_sequences,
    load_data,
    normalize_data,
    plot_loss,
    save_artifacts,
    save_local_report,
    save_metadata,
    temporal_split,
    train_model,
)

OUTPUT_ALIASES = {
    "torque": "Motor_Torque_Nm",
    "motor_torque_nm": "Motor_Torque_Nm",
    "fuel": "Fuel_Cell_Output_Current_A",
    "fuel_cell_output_current_a": "Fuel_Cell_Output_Current_A",
}


def resolve_output_name(raw_value: str):
    key = str(raw_value).strip().lower()
    if key in OUTPUT_ALIASES:
        return OUTPUT_ALIASES[key]
    for output_name in OUTPUT_NAMES:
        if output_name.lower() == key:
            return output_name
    raise ValueError(f"No reconozco la salida '{raw_value}'. Usa 'torque' o 'fuel'.")


def short_output_tag(output_name: str):
    if output_name == "Motor_Torque_Nm":
        return "TORQUE"
    return "FUEL"


def evaluate_single_output_model(model, x_test, y_test, scaler_y, output_name: str):
    y_pred = model.predict(x_test, verbose=0)
    y_test_real = scaler_y.inverse_transform(y_test).reshape(-1)
    y_pred_real = scaler_y.inverse_transform(y_pred).reshape(-1)
    rmse = float(np.sqrt(mean_squared_error(y_test_real, y_pred_real)))
    r2 = float(r2_score(y_test_real, y_pred_real))
    return {
        output_name: {
            "RMSE": rmse,
            "R2": r2,
        }
    }


def train_single_output_model(
    family: str,
    cycle_name: str,
    output_name: str,
    window_size: int = 20,
    batch_size: int = 256,
    experiment_tag: str = None,
):
    family = family.upper()
    cycle_name = cycle_name.upper()
    output_name = resolve_output_name(output_name)
    cfg = MODEL_FAMILIES[family]
    csv_path = os.path.join(DATA_DIR, f"DATA_Cycle{cycle_name}_EMS.csv")

    suffix_parts = [f"SO_{short_output_tag(output_name)}"]
    if experiment_tag:
        suffix_parts.append(str(experiment_tag).strip().replace(" ", "_"))
    model_suffix = "_" + "_".join(suffix_parts)
    model_name = f"{cfg['prefix']}{cycle_name}{model_suffix}"
    output_dir = os.path.join(cfg["models_dir"], model_name)
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 74)
    print(f"  ENTRENAMIENTO {family} - EMS UNA SOLA SALIDA")
    print("=" * 74)
    print(f"  Archivo CSV   : {os.path.abspath(csv_path)}")
    print(f"  Modelo        : {model_name}")
    print(f"  Ciclo         : {cycle_name}")
    print(f"  Salida        : {output_name}")
    print(f"  Window size   : {window_size}")
    print(f"  Batch size    : {batch_size}")
    print(f"  Output dir    : {os.path.abspath(output_dir)}")
    print("=" * 74)

    original_cfg = copy.deepcopy(MODEL_FAMILIES[family])
    MODEL_FAMILIES[family]["output_names_override"] = [output_name]

    try:
        x_raw, y_raw_all = load_data(csv_path)
        y_raw = y_raw_all[[output_name]].copy()
        x_scaled, y_scaled, scaler_x, scaler_y = normalize_data(x_raw, y_raw)
        x_seq, y_seq = create_sequences(x_scaled, y_scaled, window_size=window_size)
        (x_train, y_train), (x_val, y_val), (x_test, y_test) = temporal_split(x_seq, y_seq)

        model = build_model(family, window_size, x_train.shape[2], y_train.shape[1])
        history, train_time_sec = train_model(
            model,
            x_train,
            y_train,
            x_val,
            y_val,
            output_dir=output_dir,
            batch_size=batch_size,
        )
        plot_loss(history, os.path.join(output_dir, "loss_curve.png"))
        metrics_dict = evaluate_single_output_model(model, x_test, y_test, scaler_y, output_name)
        save_artifacts(model, scaler_x, scaler_y, output_dir)

        report_data = {
            "family": family,
            "cycle": cycle_name,
            "model_name": model_name,
            "window_size": int(window_size),
            "batch_size": int(batch_size),
            "experiment_tag": experiment_tag,
            "output_mode": "single_output",
            "output_names": [output_name],
            "epochs_trained": len(history.history["loss"]),
            "final_train_loss": float(history.history["loss"][-1]),
            "final_val_loss": float(history.history["val_loss"][-1]),
            "train_time_sec": float(train_time_sec),
            "samples": {
                "train": int(len(x_train)),
                "val": int(len(x_val)),
                "test": int(len(x_test)),
            },
            "metrics": metrics_dict,
        }
        save_metadata(
            output_dir,
            {
                "model_name": model_name,
                "family": family,
                "cycle": cycle_name,
                "window_size": int(window_size),
                "batch_size": int(batch_size),
                "experiment_tag": experiment_tag,
                "output_mode": "single_output",
                "output_names_override": [output_name],
            },
        )
        save_local_report(output_dir, report_data)
        print(f"[OK] Modelo de salida unica guardado en: {output_dir}")
        return report_data
    finally:
        MODEL_FAMILIES[family] = original_cfg


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Entrena un modelo EMS para una sola salida.")
    parser.add_argument("family", help="Familia del modelo: LSTM, GRU o TCN")
    parser.add_argument("cycle", help="Ciclo a entrenar, por ejemplo HWFET")
    parser.add_argument("output", help="Salida objetivo: torque o fuel")
    parser.add_argument("--window-size", type=int, default=20, help="Ventana temporal")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--tag", default=None, help="Sufijo opcional")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    train_single_output_model(
        family=args.family,
        cycle_name=args.cycle,
        output_name=args.output,
        window_size=args.window_size,
        batch_size=args.batch_size,
        experiment_tag=args.tag,
    )
