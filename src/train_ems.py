"""
Entrena un solo modelo EMS indicando familia y ciclo.

Uso:
    python src/train_ems.py LSTM US06
    python src/train_ems.py GRU HWFET
    python src/train_ems.py TCN ECE15
"""

import argparse
import sys

from ems_core import run_single_training


def parse_dilations(raw_value):
    values = []
    for chunk in raw_value.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            values.append(int(chunk))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                "El valor de --dilations debe ser una lista de enteros separada por comas, por ejemplo 1,2,8"
            ) from exc
    if not values:
        raise argparse.ArgumentTypeError(
            "Debes indicar al menos una dilation en --dilations, por ejemplo 1,2,8"
        )
    return values


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Entrena un modelo EMS individual.")
    parser.add_argument("family", help="Familia del modelo: LSTM, GRU o TCN")
    parser.add_argument("cycle", help="Ciclo a entrenar, por ejemplo HWFET")
    parser.add_argument("--window-size", type=int, default=20, help="Ventana temporal a usar")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size para entrenamiento")
    parser.add_argument("--torque-weight", type=float, default=None, help="Peso de perdida para Motor_Torque_Nm")
    parser.add_argument("--fuel-weight", type=float, default=None, help="Peso de perdida para Fuel_Cell_Output_Current_A")
    parser.add_argument("--separate-heads", action="store_true", help="Usa dos cabezales de salida separados en TCN")
    parser.add_argument("--dropout", type=float, default=None, help="Dropout opcional para el experimento")
    parser.add_argument("--filters1", type=int, default=None, help="Filtros del primer bloque TCN")
    parser.add_argument("--filters2", type=int, default=None, help="Filtros del segundo y tercer bloque TCN")
    parser.add_argument("--dense-units", type=int, default=None, help="Neuronas de la capa densa")
    parser.add_argument("--kernel-size", type=int, default=None, help="Kernel size TCN")
    parser.add_argument(
        "--dilations",
        type=parse_dilations,
        default=None,
        help="Dilations TCN separadas por comas, por ejemplo 1,2,8",
    )
    parser.add_argument("--tag", default=None, help="Sufijo opcional para identificar el experimento")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    family = args.family.upper()
    cycle = args.cycle.upper()
    config_overrides = {}
    if args.dropout is not None:
        config_overrides["dropout_rate"] = float(args.dropout)
    if args.filters1 is not None:
        config_overrides["filters_1"] = int(args.filters1)
    if args.filters2 is not None:
        config_overrides["filters_2"] = int(args.filters2)
    if args.dense_units is not None:
        config_overrides["dense_units"] = int(args.dense_units)
    if args.kernel_size is not None:
        config_overrides["kernel_size"] = int(args.kernel_size)
    if args.dilations is not None:
        config_overrides["dilations"] = list(args.dilations)
    if args.torque_weight is not None:
        config_overrides["loss_weights"] = config_overrides.get("loss_weights", {})
        config_overrides["loss_weights"]["Motor_Torque_Nm"] = float(args.torque_weight)
    if args.fuel_weight is not None:
        config_overrides["loss_weights"] = config_overrides.get("loss_weights", {})
        config_overrides["loss_weights"]["Fuel_Cell_Output_Current_A"] = float(args.fuel_weight)
    if args.separate_heads:
        config_overrides["separate_heads"] = True
    run_single_training(
        family,
        cycle,
        window_size=args.window_size,
        batch_size=args.batch_size,
        experiment_tag=args.tag,
        config_overrides=config_overrides or None,
    )
