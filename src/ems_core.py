"""
Nucleo comun del proyecto EMS para LSTM, GRU y TCN.
"""

import glob
import json
import os
import pickle
import time

os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.callbacks import BackupAndRestore, ModelCheckpoint
from tensorflow.keras.callbacks import Callback
from tensorflow.keras.utils import Sequence
from tensorflow.keras.layers import (
    Add,
    BatchNormalization,
    Concatenate,
    Conv1D,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    GRU,
    Input,
    LSTM,
    ReLU,
    SpatialDropout1D,
)
from tensorflow.keras.models import Model, Sequential, load_model

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA_DIR = os.path.join(ROOT_DIR, "Entradas y Salidas")
CONSOLIDATED_REPORT = os.path.join(ROOT_DIR, "models_report_all.json")

SEED = 42
WINDOW_SIZE = 20
STEP_AHEAD = 0
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
CHUNK_SIZE = 500_000
EPOCHS_MAX = 20
BATCH_SIZE = 256
PATIENCE_ES = 5
PATIENCE_LR = 3

INPUT_COLS = [
    "Pedal_position",
    "Car_Speed",
    "Motor_Speed",
    "FC_Current_A",
    "FC_Voltage_V",
    "Batt_SOC",
    "Batt_Current_A",
    "Batt_Voltage_V",
]
OUTPUT_NAMES = ["Motor_Torque_Nm", "Fuel_Cell_Output_Current_A"]

MODEL_FAMILIES = {
    "LSTM": {
        "models_dir": os.path.join(ROOT_DIR, "LSTM", "models"),
        "prefix": "LSTM_EMS_",
        "units_1": 128,
        "units_2": 64,
        "dense_units": 50,
        "dropout_rate": 0.2,
        "separate_heads": False,
        "loss_weights": {
            "Motor_Torque_Nm": 1.0,
            "Fuel_Cell_Output_Current_A": 1.0,
        },
    },
    "GRU": {
        "models_dir": os.path.join(ROOT_DIR, "GRU", "models"),
        "prefix": "GRU_EMS_",
        "units_1": 128,
        "units_2": 64,
        "dense_units": 50,
        "dropout_rate": 0.2,
        "separate_heads": False,
        "loss_weights": {
            "Motor_Torque_Nm": 1.0,
            "Fuel_Cell_Output_Current_A": 1.0,
        },
    },
    "TCN": {
        "models_dir": os.path.join(ROOT_DIR, "TCN", "models"),
        "prefix": "TCN_EMS_",
        "filters_1": 64,
        "filters_2": 128,
        "kernel_size": 3,
        "dilations": [1, 2, 4],
        "dense_units": 50,
        "dropout_rate": 0.2,
        "separate_heads": False,
        "loss_weights": {
            "Motor_Torque_Nm": 1.0,
            "Fuel_Cell_Output_Current_A": 1.0,
        },
    },
}

VARIABLES_INFO = {
    "Pedal_position": "Posicion del pedal del acelerador (%). Indica la demanda de potencia del conductor.",
    "Car_Speed": "Velocidad del vehiculo (km/h o m/s, segun el dataset).",
    "Motor_Speed": "Velocidad angular del motor electrico (rpm).",
    "FC_Current_A": "Corriente electrica generada por la pila de combustible (A).",
    "FC_Voltage_V": "Voltaje de salida de la pila de combustible (V).",
    "Batt_SOC": "Estado de carga (State of Charge) de la bateria (% o fraccion).",
    "Batt_Current_A": "Corriente de la bateria (positiva = descarga, negativa = carga) (A).",
    "Batt_Voltage_V": "Voltaje terminal de la bateria (V).",
    "Motor_Torque_Nm": "Torque de salida del motor electrico (Nm).",
    "Fuel_Cell_Output_Current_A": "Corriente total entregada por la celda de combustible al sistema (A).",
}

CYCL_DESCRIPTIONS = {
    "ECE15": "Ciclo urbano europeo (baja velocidad, muchas paradas).",
    "HWFET": "Highway Fuel Economy Test - ciclo de carretera a velocidad constante.",
    "SC03": "Ciclo con aire acondicionado encendido (carga adicional).",
    "UDDS": "Urban Dynamometer Driving Schedule - ciclo urbano estadounidense.",
    "US06": "Ciclo agresivo con aceleraciones y desaceleraciones bruscas.",
}

np.random.seed(SEED)
tf.random.set_seed(SEED)

for _gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except Exception:
        pass


def extract_cycle_name(filename: str) -> str:
    base = os.path.basename(filename)
    if "Cycle" in base and "_EMS.csv" in base:
        start = base.index("Cycle") + len("Cycle")
        end = base.index("_EMS.csv")
        return base[start:end].strip("()")
    return base.replace(".csv", "").replace("DATA_", "")


def detect_family(model_name: str):
    for family, cfg in MODEL_FAMILIES.items():
        if model_name.startswith(cfg["prefix"]):
            return family
    return None


def load_data(csv_path: str, chunk_size: int = CHUNK_SIZE):
    print(f"[INFO] Cargando datos por chunks desde: {os.path.abspath(csv_path)}")

    header = pd.read_csv(csv_path, nrows=0)
    missing = [c for c in INPUT_COLS + OUTPUT_NAMES if c not in header.columns]
    if missing:
        raise ValueError(f"Faltan columnas en el CSV: {missing}")

    x_chunks, y_chunks = [], []
    chunk_iter = pd.read_csv(
        csv_path,
        usecols=INPUT_COLS + OUTPUT_NAMES,
        chunksize=chunk_size,
        low_memory=False,
    )

    for i, chunk in enumerate(chunk_iter):
        chunk = chunk.astype(np.float32)
        mask = ~chunk.isnull().any(axis=1)
        clean = chunk[mask]
        x_chunks.append(clean[INPUT_COLS])
        y_chunks.append(clean[OUTPUT_NAMES])
        print(f"  Chunk {i+1}: {len(chunk)} filas -> {len(clean)} limpias")

    X = pd.concat(x_chunks, ignore_index=True)
    Y = pd.concat(y_chunks, ignore_index=True)
    print(f"[INFO] Datos finales -> X: {X.shape}, Y: {Y.shape}")
    print(f"[OK] Carga de datos completada. Total de chunks procesados: {i+1}")
    return X, Y


def normalize_data(X, Y, scaler_X=None, scaler_Y=None):
    if scaler_X is None:
        scaler_X = StandardScaler()
        X_scaled = scaler_X.fit_transform(X)
    else:
        X_scaled = scaler_X.transform(X)

    if scaler_Y is None:
        scaler_Y = StandardScaler()
        Y_scaled = scaler_Y.fit_transform(Y)
    else:
        Y_scaled = scaler_Y.transform(Y)

    return X_scaled, Y_scaled, scaler_X, scaler_Y


def create_sequences(X, Y, window_size=WINDOW_SIZE, step_ahead=STEP_AHEAD):
    X_seq, Y_seq = [], []
    n = len(X)
    for i in range(window_size, n - step_ahead):
        X_seq.append(X[i - window_size:i])
        Y_seq.append(Y[i + step_ahead])

    X_seq = np.array(X_seq, dtype=np.float32)
    Y_seq = np.array(Y_seq, dtype=np.float32)
    print(f"[INFO] Secuencias generadas -> X_seq: {X_seq.shape}, Y_seq: {Y_seq.shape}")
    return X_seq, Y_seq


def temporal_split(X, Y, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, test_ratio=TEST_RATIO):
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6, "Las proporciones deben sumar 1.0"

    n = len(X)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val

    X_train = X[:n_train]
    Y_train = Y[:n_train]
    X_val = X[n_train:n_train + n_val]
    Y_val = Y[n_train:n_train + n_val]
    X_test = X[n_train + n_val:n_train + n_val + n_test]
    Y_test = Y[n_train + n_val:n_train + n_val + n_test]

    print(f"[INFO] Division temporal -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    return (X_train, Y_train), (X_val, Y_val), (X_test, Y_test)


def residual_block(x, filters, kernel_size, dilation_rate, dropout_rate, block_name):
    residual = x
    if int(x.shape[-1]) != filters:
        residual = Conv1D(filters, kernel_size=1, padding="same", name=f"{block_name}_proj")(residual)

    y = Conv1D(filters, kernel_size, dilation_rate=dilation_rate, padding="causal", name=f"{block_name}_conv1")(x)
    y = BatchNormalization(name=f"{block_name}_bn1")(y)
    y = ReLU(name=f"{block_name}_relu1")(y)
    y = SpatialDropout1D(dropout_rate, name=f"{block_name}_drop1")(y)

    y = Conv1D(filters, kernel_size, dilation_rate=dilation_rate, padding="causal", name=f"{block_name}_conv2")(y)
    y = BatchNormalization(name=f"{block_name}_bn2")(y)
    y = ReLU(name=f"{block_name}_relu2")(y)
    y = SpatialDropout1D(dropout_rate, name=f"{block_name}_drop2")(y)

    out = Add(name=f"{block_name}_add")([residual, y])
    out = ReLU(name=f"{block_name}_out")(out)
    return out


def build_model(family: str, window_size, n_features, n_outputs):
    family = family.upper()
    cfg = MODEL_FAMILIES[family]
    loss_weights_cfg = cfg.get("loss_weights", {})
    active_output_names = list(cfg.get("output_names_override", OUTPUT_NAMES[:n_outputs]))
    output_weights = [float(loss_weights_cfg.get(output_name, 1.0)) for output_name in active_output_names]
    separate_heads = bool(cfg.get("separate_heads", False))

    def weighted_mse(y_true, y_pred):
        weights = tf.constant(output_weights, dtype=tf.float32)
        err = tf.square(y_true - y_pred) * weights
        return tf.reduce_mean(err, axis=-1)

    if family == "LSTM":
        model = Sequential([
            Input(shape=(window_size, n_features)),
            LSTM(cfg["units_1"], return_sequences=True),
            Dropout(cfg["dropout_rate"]),
            LSTM(cfg["units_2"], return_sequences=False),
            Dropout(cfg["dropout_rate"]),
            Dense(cfg["dense_units"], activation="relu"),
            Dense(n_outputs, activation="linear"),
        ])
    elif family == "GRU":
        model = Sequential([
            Input(shape=(window_size, n_features)),
            GRU(cfg["units_1"], return_sequences=True),
            Dropout(cfg["dropout_rate"]),
            GRU(cfg["units_2"], return_sequences=False),
            Dropout(cfg["dropout_rate"]),
            Dense(cfg["dense_units"], activation="relu"),
            Dense(n_outputs, activation="linear"),
        ])
    else:
        inputs = Input(shape=(window_size, n_features), name="input_sequence")
        x = residual_block(inputs, cfg["filters_1"], cfg["kernel_size"], cfg["dilations"][0], cfg["dropout_rate"], "tcn_block1")
        x = residual_block(x, cfg["filters_2"], cfg["kernel_size"], cfg["dilations"][1], cfg["dropout_rate"], "tcn_block2")
        x = residual_block(x, cfg["filters_2"], cfg["kernel_size"], cfg["dilations"][2], cfg["dropout_rate"], "tcn_block3")
        x = GlobalAveragePooling1D(name="temporal_pool")(x)
        x = Dense(cfg["dense_units"], activation="relu", name="dense_hidden")(x)
        x = Dropout(cfg["dropout_rate"], name="dense_dropout")(x)
        if separate_heads:
            head_units = max(16, int(cfg["dense_units"]) // 2)
            torque_head = Dense(head_units, activation="relu", name="torque_head_hidden")(x)
            torque_out = Dense(1, activation="linear", name="torque_output")(torque_head)
            fuel_head = Dense(head_units, activation="relu", name="fuel_head_hidden")(x)
            fuel_out = Dense(1, activation="linear", name="fuel_output")(fuel_head)
            outputs = Concatenate(name="regression_output")([torque_out, fuel_out])
        else:
            outputs = Dense(n_outputs, activation="linear", name="regression_output")(x)
        model = Model(inputs=inputs, outputs=outputs, name="tcn_ems_model")

    model.compile(optimizer="adam", loss=weighted_mse, metrics=["mae"])
    try:
        model.summary(line_length=120)
    except ValueError:
        print("[INFO] No se pudo imprimir el resumen completo del modelo por el ancho de la consola.")
    print(
        f"[INFO] Pesos de perdida -> "
        + ", ".join(
            f"{output_name}={float(loss_weights_cfg.get(output_name, 1.0)):.3f}"
            for output_name in active_output_names
        )
    )
    if family == "TCN":
        print(f"[INFO] Cabezales separados TCN -> {'SI' if separate_heads else 'NO'}")
    return model


def train_model(model, X_train, Y_train, X_val, Y_val, output_dir=None, epochs=EPOCHS_MAX, batch_size=BATCH_SIZE):
    class NumpyBatchSequence(Sequence):
        def __init__(self, X_data, Y_data, batch_size, shuffle=False):
            self.X_data = X_data
            self.Y_data = Y_data
            self.batch_size = int(batch_size)
            self.shuffle = shuffle
            self.indices = np.arange(len(X_data))
            if self.shuffle:
                rng = np.random.default_rng(SEED)
                rng.shuffle(self.indices)

        def __len__(self):
            return int(np.ceil(len(self.indices) / self.batch_size))

        def __getitem__(self, idx):
            start = idx * self.batch_size
            end = min(start + self.batch_size, len(self.indices))
            batch_idx = self.indices[start:end]
            return self.X_data[batch_idx], self.Y_data[batch_idx]

        def on_epoch_end(self):
            if self.shuffle:
                np.random.shuffle(self.indices)

    class ProgressLogger(Callback):
        def __init__(self, total_epochs, output_dir=None):
            super().__init__()
            self.total_epochs = int(total_epochs)
            self.output_dir = output_dir
            self.train_start = None
            self.epoch_start = None
            self.epoch_durations = []
            self.progress_txt = None
            if output_dir:
                self.progress_txt = os.path.join(output_dir, "progreso_entrenamiento.txt")

        def _format_seconds(self, seconds):
            seconds = max(0, int(seconds))
            h = seconds // 3600
            m = (seconds % 3600) // 60
            s = seconds % 60
            if h > 0:
                return f"{h}h {m}m {s}s"
            if m > 0:
                return f"{m}m {s}s"
            return f"{s}s"

        def _write_progress_file(self, lines):
            if not self.progress_txt:
                return
            with open(self.progress_txt, "w", encoding="utf-8") as fp:
                fp.write("\n".join(lines) + "\n")

        def on_train_begin(self, logs=None):
            self.train_start = time.time()
            print("=" * 70)
            print("INICIO DE ENTRENAMIENTO")
            print("=" * 70)
            print(f"Epocas maximas       : {self.total_epochs}")
            print("Se mostrara progreso aproximado al final de cada epoca.")
            print("=" * 70)
            self._write_progress_file(
                [
                    "PROGRESO DE ENTRENAMIENTO",
                    "=" * 50,
                    f"Epocas maximas: {self.total_epochs}",
                    "Entrenamiento iniciado.",
                ]
            )

        def on_epoch_begin(self, epoch, logs=None):
            self.epoch_start = time.time()
            print("-" * 70)
            print(f"Iniciando epoca {epoch + 1}/{self.total_epochs}")

        def on_epoch_end(self, epoch, logs=None):
            now = time.time()
            epoch_duration = now - self.epoch_start
            self.epoch_durations.append(epoch_duration)
            elapsed_total = now - self.train_start
            avg_epoch = sum(self.epoch_durations) / len(self.epoch_durations)
            epochs_completed = epoch + 1
            epochs_remaining = max(self.total_epochs - epochs_completed, 0)
            remaining_est = avg_epoch * epochs_remaining

            loss = None if logs is None else logs.get("loss")
            val_loss = None if logs is None else logs.get("val_loss")

            print(
                f"Epoca {epochs_completed}/{self.total_epochs} completada | "
                f"duracion={self._format_seconds(epoch_duration)} | "
                f"transcurrido={self._format_seconds(elapsed_total)} | "
                f"restante aprox={self._format_seconds(remaining_est)}"
            )
            if loss is not None and val_loss is not None:
                print(f"loss={loss:.6f} | val_loss={val_loss:.6f}")

            self._write_progress_file(
                [
                    "PROGRESO DE ENTRENAMIENTO",
                    "=" * 50,
                    f"Epocas maximas        : {self.total_epochs}",
                    f"Epocas completadas    : {epochs_completed}",
                    f"Duracion ultima epoca : {self._format_seconds(epoch_duration)}",
                    f"Tiempo transcurrido   : {self._format_seconds(elapsed_total)}",
                    f"Tiempo restante aprox : {self._format_seconds(remaining_est)}",
                    f"loss                  : {loss:.6f}" if loss is not None else "loss                  : N/A",
                    f"val_loss              : {val_loss:.6f}" if val_loss is not None else "val_loss              : N/A",
                ]
            )

        def on_train_end(self, logs=None):
            total = time.time() - self.train_start
            print("=" * 70)
            print("ENTRENAMIENTO FINALIZADO")
            print("=" * 70)
            print(f"Tiempo total         : {self._format_seconds(total)}")
            self._write_progress_file(
                [
                    "PROGRESO DE ENTRENAMIENTO",
                    "=" * 50,
                    "Estado: FINALIZADO",
                    f"Tiempo total: {self._format_seconds(total)}",
                ]
            )

    callbacks = []

    if output_dir:
        backup_dir = os.path.join(output_dir, "training_backup")
        best_ckpt_path = os.path.join(output_dir, "best_during_training.keras")
        callbacks.extend(
            [
                BackupAndRestore(backup_dir=backup_dir, delete_checkpoint=False),
                ModelCheckpoint(
                    filepath=best_ckpt_path,
                    monitor="val_loss",
                    save_best_only=True,
                    save_weights_only=False,
                    verbose=1,
                ),
            ]
        )

    callbacks = [
        ProgressLogger(total_epochs=epochs, output_dir=output_dir),
        *callbacks,
        EarlyStopping(monitor="val_loss", patience=PATIENCE_ES, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=PATIENCE_LR, min_lr=1e-6, verbose=1),
    ]

    train_ds = NumpyBatchSequence(X_train, Y_train, batch_size=batch_size, shuffle=True)
    val_ds = NumpyBatchSequence(X_val, Y_val, batch_size=batch_size, shuffle=False)

    start = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )
    elapsed = time.time() - start
    return history, elapsed


def plot_loss(history, save_path):
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    epochs = range(1, len(loss) + 1)
    best_epoch = int(np.argmin(val_loss)) + 1

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, loss, "b-o", markersize=5, label="Entrenamiento (MSE)")
    ax.plot(epochs, val_loss, "r-s", markersize=5, label="Validacion (MSE)")
    ax.axvline(best_epoch, color="green", linestyle="--", alpha=0.7, label=f"Mejor val epoch = {best_epoch}")
    ax.set_xlabel("Epoca")
    ax.set_ylabel("Perdida (MSE)")
    ax.set_title("Evolucion de la perdida durante el entrenamiento")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.text(
        0.98,
        0.95,
        f"Final train loss: {loss[-1]:.2e}\nFinal val loss: {val_loss[-1]:.2e}",
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )
    max_val = max(max(loss), max(val_loss))
    min_val = min(min(loss), min(val_loss))
    if max_val / (min_val + 1e-10) > 10:
        ax.set_yscale("log")
        ax.set_title("Evolucion de la perdida (escala log)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"[INFO] Grafica de perdida guardada en: {save_path}")


def evaluate_model(model, X_test, Y_test, scaler_Y, output_dir):
    Y_pred = model.predict(X_test)
    Y_test_real = scaler_Y.inverse_transform(Y_test)
    Y_pred_real = scaler_Y.inverse_transform(Y_pred)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for i, name in enumerate(OUTPUT_NAMES):
        ax = axes[i]
        ax.scatter(Y_test_real[:, i], Y_pred_real[:, i], alpha=0.25, s=8, color="steelblue", edgecolors="none")
        lims = [np.min([Y_test_real[:, i], Y_pred_real[:, i]]), np.max([Y_test_real[:, i], Y_pred_real[:, i]])]
        ax.plot(lims, lims, "r--", lw=2, label="Ideal y=x")
        rmse = np.sqrt(mean_squared_error(Y_test_real[:, i], Y_pred_real[:, i]))
        r2 = r2_score(Y_test_real[:, i], Y_pred_real[:, i])
        ax.set_xlabel("Real", fontsize=11)
        ax.set_ylabel("Predicho", fontsize=11)
        ax.set_title(f"Dispersion: {name}", fontsize=12, fontweight="bold")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)
        ax.text(
            0.05,
            0.95,
            f"RMSE = {rmse:.4f}\nR2 = {r2:.4f}",
            transform=ax.transAxes,
            fontsize=11,
            verticalalignment="top",
            horizontalalignment="left",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", edgecolor="gray", alpha=0.9),
        )
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "scatter_test.png"), dpi=300)
    plt.close(fig)

    n_zoom = 200
    start_idx = len(Y_test_real) // 4
    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    for i, name in enumerate(OUTPUT_NAMES):
        ax = axes[i]
        t = np.arange(n_zoom)
        ax.plot(t, Y_test_real[start_idx:start_idx + n_zoom, i], label="Real", color="black", linewidth=1.5)
        ax.plot(t, Y_pred_real[start_idx:start_idx + n_zoom, i], label="Predicho", color="crimson", linewidth=1.2, linestyle="--", alpha=0.85)
        ax.fill_between(t, Y_test_real[start_idx:start_idx + n_zoom, i], Y_pred_real[start_idx:start_idx + n_zoom, i], color="gold", alpha=0.2, label="Error (relleno)")
        ax.set_title(f"Serie temporal ZOOM ({n_zoom} muestras): {name}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Muestra (zoom)", fontsize=11)
        ax.set_ylabel(name, fontsize=11)
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "time_series_test.png"), dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for i, name in enumerate(OUTPUT_NAMES):
        ax = axes[i]
        residuals = Y_pred_real[:, i] - Y_test_real[:, i]
        ax.hist(residuals, bins=100, color="mediumpurple", edgecolor="white", alpha=0.85)
        ax.axvline(0, color="red", linestyle="--", linewidth=2, label="Error = 0")
        ax.set_xlabel(f"Error residual ({name})", fontsize=11)
        ax.set_ylabel("Frecuencia", fontsize=11)
        ax.set_title(f"Distribucion del error: {name}\nMedia={np.mean(residuals):.4f}, Std={np.std(residuals):.4f}", fontsize=12, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "residuals_histogram.png"), dpi=300)
    plt.close(fig)

    n_err = min(2000, len(Y_test_real))
    fig, axes = plt.subplots(2, 1, figsize=(13, 7))
    for i, name in enumerate(OUTPUT_NAMES):
        ax = axes[i]
        abs_err = np.abs(Y_pred_real[:n_err, i] - Y_test_real[:n_err, i])
        ax.plot(abs_err, color="darkorange", linewidth=0.8, alpha=0.9)
        ax.axhline(np.mean(abs_err), color="navy", linestyle="--", linewidth=2, label=f"MAE promedio = {np.mean(abs_err):.4f}")
        ax.set_xlabel("Muestra", fontsize=11)
        ax.set_ylabel("Error absoluto |pred - real|", fontsize=11)
        ax.set_title(f"Error absoluto a lo largo del tiempo: {name}", fontsize=12, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "error_vs_time.png"), dpi=300)
    plt.close(fig)

    metrics_dict = {}
    for i, name in enumerate(OUTPUT_NAMES):
        metrics_dict[name] = {
            "RMSE": float(np.sqrt(mean_squared_error(Y_test_real[:, i], Y_pred_real[:, i]))),
            "R2": float(r2_score(Y_test_real[:, i], Y_pred_real[:, i])),
        }
    return Y_pred_real, metrics_dict


def save_artifacts(model, scaler_X, scaler_Y, output_dir):
    model_file = os.path.join(output_dir, "model.keras")
    scaler_x_file = os.path.join(output_dir, "scaler_X.pkl")
    scaler_y_file = os.path.join(output_dir, "scaler_Y.pkl")
    model.save(model_file)
    with open(scaler_x_file, "wb") as f:
        pickle.dump(scaler_X, f)
    with open(scaler_y_file, "wb") as f:
        pickle.dump(scaler_Y, f)
    print(f"[INFO] Modelo y escaladores guardados en: {output_dir}")


def save_metadata(output_dir, metadata):
    with open(os.path.join(output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def predict_ems(model, scaler_X, scaler_Y, input_window):
    if input_window.ndim == 2:
        input_window = np.expand_dims(input_window, axis=0)
    window_flat = input_window.reshape(-1, input_window.shape[-1])
    window_scaled = scaler_X.transform(window_flat).reshape(input_window.shape)
    pred_scaled = model.predict(window_scaled, verbose=0)
    pred_real = scaler_Y.inverse_transform(pred_scaled)
    return pred_real.flatten()


def list_available_models(family: str = None):
    families = [family.upper()] if family else list(MODEL_FAMILIES.keys())
    models = []
    for fam in families:
        cfg = MODEL_FAMILIES[fam]
        if not os.path.isdir(cfg["models_dir"]):
            continue
        for entry in os.listdir(cfg["models_dir"]):
            d = os.path.join(cfg["models_dir"], entry)
            if os.path.isfile(os.path.join(d, "model.keras")) and os.path.isfile(os.path.join(d, "scaler_X.pkl")) and os.path.isfile(os.path.join(d, "scaler_Y.pkl")):
                models.append(entry)
    return sorted(models)


def resolve_model_name(model_ref: str, family: str = None):
    if not model_ref:
        return None, "Debes indicar un modelo o ciclo."
    family = family.upper() if family else None
    if detect_family(model_ref):
        resolved_family = detect_family(model_ref)
        path = os.path.join(MODEL_FAMILIES[resolved_family]["models_dir"], model_ref)
        if os.path.isdir(path):
            return model_ref, None
        return None, f"No encontre el modelo '{model_ref}'."

    candidates = []
    for fam in ([family] if family else MODEL_FAMILIES.keys()):
        for model_name in list_available_models(fam):
            if model_ref.lower() in model_name.lower():
                candidates.append(model_name)

    if not candidates:
        return None, f"No encontre un modelo que coincida con '{model_ref}'."
    if len(candidates) > 1:
        return None, "Coinciden varios modelos: " + ", ".join(candidates[:10]) + "."
    return candidates[0], None


def load_model_artifacts(model_name: str):
    family = detect_family(model_name)
    if not family:
        raise ValueError(f"No pude detectar la familia del modelo '{model_name}'.")
    d = os.path.join(MODEL_FAMILIES[family]["models_dir"], model_name)
    model = load_model(os.path.join(d, "model.keras"), compile=False)
    with open(os.path.join(d, "scaler_X.pkl"), "rb") as f:
        scaler_X = pickle.load(f)
    with open(os.path.join(d, "scaler_Y.pkl"), "rb") as f:
        scaler_Y = pickle.load(f)
    metadata = {
        "model_name": model_name,
        "family": family,
        "window_size": WINDOW_SIZE,
    }
    metadata_path = os.path.join(d, "metadata.json")
    report_path = os.path.join(d, "report.json")
    if os.path.isfile(metadata_path):
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata.update(json.load(f))
    elif os.path.isfile(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            report_data = json.load(f)
        metadata["window_size"] = int(report_data.get("window_size", WINDOW_SIZE))
        metadata["cycle"] = report_data.get("cycle")
    return model, scaler_X, scaler_Y, metadata


def save_local_report(output_dir, report_data):
    json_path = os.path.join(output_dir, "report.json")
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(report_data, fp, indent=2, ensure_ascii=False)

    txt_path = os.path.join(output_dir, "report.txt")
    with open(txt_path, "w", encoding="utf-8") as fp:
        fp.write(f"{'='*60}\n")
        fp.write(f"  REPORTE DE ENTRENAMIENTO - {report_data['model_name']}\n")
        fp.write(f"{'='*60}\n\n")
        fp.write(f"Familia              : {report_data['family']}\n")
        fp.write(f"Ciclo                : {report_data['cycle']}\n")
        fp.write(f"Epocas entrenadas    : {report_data['epochs_trained']}\n")
        fp.write(f"Train samples        : {report_data['samples']['train']:,}\n")
        fp.write(f"Val samples          : {report_data['samples']['val']:,}\n")
        fp.write(f"Test samples         : {report_data['samples']['test']:,}\n")
        fp.write(f"Tiempo entrenamiento : {report_data['train_time_sec']:.2f} s\n")
        fp.write(f"Train loss final     : {report_data['final_train_loss']:.6e}\n")
        fp.write(f"Val loss final       : {report_data['final_val_loss']:.6e}\n\n")
        fp.write("Metricas en Test:\n")
        for var, vals in report_data["metrics"].items():
            fp.write(f"  {var}:\n")
            fp.write(f"    RMSE = {vals['RMSE']:.4f}\n")
            fp.write(f"    R2   = {vals['R2']:.4f}\n")
        fp.write(f"\n{'='*60}\n")


def load_reports(family: str = None):
    families = [family.upper()] if family else list(MODEL_FAMILIES.keys())
    reports = []
    for fam in families:
        cfg = MODEL_FAMILIES[fam]
        pattern = os.path.join(cfg["models_dir"], f"{cfg['prefix']}*", "report.json")
        for report_path in sorted(glob.glob(pattern)):
            try:
                with open(report_path, "r", encoding="utf-8") as fp:
                    data = json.load(fp)
                data.setdefault("family", fam)
                data.setdefault("cycle", data.get("model_name", "").replace(cfg["prefix"], ""))
                reports.append(data)
            except Exception:
                pass
    return reports


def persist_consolidated_report():
    with open(CONSOLIDATED_REPORT, "w", encoding="utf-8") as fp:
        json.dump(load_reports(), fp, indent=2, ensure_ascii=False)


def run_single_training(
    family: str,
    cycle_name: str,
    window_size: int = WINDOW_SIZE,
    batch_size: int = BATCH_SIZE,
    experiment_tag: str = None,
    config_overrides: dict = None,
):
    family = family.upper()
    cycle_name = cycle_name.upper()
    cfg = MODEL_FAMILIES[family]
    csv_path = os.path.join(DATA_DIR, f"DATA_Cycle{cycle_name}_EMS.csv")
    if window_size < 2:
        raise ValueError("window_size debe ser al menos 2.")

    suffix_parts = []
    if experiment_tag:
        suffix_parts.append(str(experiment_tag).strip().replace(" ", "_"))
    elif window_size != WINDOW_SIZE:
        suffix_parts.append(f"W{window_size}")
    model_suffix = f"_{'_'.join(suffix_parts)}" if suffix_parts else ""
    model_name = f"{cfg['prefix']}{cycle_name}{model_suffix}"
    output_dir = os.path.join(cfg["models_dir"], model_name)
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print(f"  ENTRENAMIENTO {family} - EMS PREDICCION")
    print("=" * 70)
    print(f"  Archivo CSV : {os.path.abspath(csv_path)}")
    print(f"  Modelo      : {model_name}")
    print(f"  Window size : {window_size}")
    print(f"  Batch size  : {batch_size}")
    print(f"  Output dir  : {os.path.abspath(output_dir)}")
    print("=" * 70)

    original_cfg = dict(MODEL_FAMILIES[family])
    if config_overrides:
        MODEL_FAMILIES[family].update(config_overrides)
        print(f"  Overrides    : {config_overrides}")

    try:
        X_raw, Y_raw = load_data(csv_path)
        X_scaled, Y_scaled, scaler_X, scaler_Y = normalize_data(X_raw, Y_raw)
        X_seq, Y_seq = create_sequences(X_scaled, Y_scaled, window_size=window_size)
        (X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = temporal_split(X_seq, Y_seq)

        model = build_model(family, window_size, X_train.shape[2], Y_train.shape[1])
        history, train_time_sec = train_model(
            model,
            X_train,
            Y_train,
            X_val,
            Y_val,
            output_dir=output_dir,
            batch_size=batch_size,
        )
        plot_loss(history, os.path.join(output_dir, "loss_curve.png"))
        _, metrics_dict = evaluate_model(model, X_test, Y_test, scaler_Y, output_dir)
        save_artifacts(model, scaler_X, scaler_Y, output_dir)

        report_data = {
            "family": family,
            "cycle": cycle_name,
            "model_name": model_name,
            "window_size": int(window_size),
            "batch_size": int(batch_size),
            "experiment_tag": experiment_tag,
            "config_overrides": config_overrides or {},
            "epochs_trained": len(history.history["loss"]),
            "final_train_loss": float(history.history["loss"][-1]),
            "final_val_loss": float(history.history["val_loss"][-1]),
            "train_time_sec": float(train_time_sec),
            "samples": {
                "train": int(len(X_train)),
                "val": int(len(X_val)),
                "test": int(len(X_test)),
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
                "config_overrides": config_overrides or {},
            },
        )
        save_local_report(output_dir, report_data)
        persist_consolidated_report()
        return report_data
    finally:
        MODEL_FAMILIES[family] = original_cfg


def run_all_trainings(family: str = None):
    pattern = os.path.join(DATA_DIR, "DATA_Cycle*_EMS.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No se encontraron CSV en {pattern}")

    families = [family.upper()] if family else list(MODEL_FAMILIES.keys())
    reports = []
    for fam in families:
        for csv_file in files:
            cycle = extract_cycle_name(csv_file)
            try:
                reports.append(run_single_training(fam, cycle))
            except Exception as e:
                reports.append({"family": fam, "cycle": cycle, "error": str(e)})
                print(f"[ERROR] Fallo en {fam} - {cycle}: {e}")
    return reports
