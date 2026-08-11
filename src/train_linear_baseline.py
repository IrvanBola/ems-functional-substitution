"""
Entrena una linea base de regresion lineal multiple por ciclo.

Uso:
    python src/train_linear_baseline.py US06
    python src/train_linear_baseline.py ECE15 --window-size 20
"""

import argparse
import sys

from linear_baseline import run_linear_training


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Entrena una linea base de regresion lineal para EMS.")
    parser.add_argument("cycle", help="Ciclo a entrenar, por ejemplo US06")
    parser.add_argument("--window-size", type=int, default=20, help="Ventana temporal a usar")
    parser.add_argument("--tag", default=None, help="Sufijo opcional para identificar el experimento")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    run_linear_training(args.cycle, window_size=args.window_size, experiment_tag=args.tag)
