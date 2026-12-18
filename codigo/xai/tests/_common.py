"""Utilidades compartidas por las comprobaciones: registro PASS/FAIL, datos de CMC (solo TRAIN),
ajuste de TINTOlib y una CNN pequeña de PyTorch con pesos aleatorios."""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

CODIGO = Path(__file__).resolve().parents[2]
if str(CODIGO) not in sys.path:
    sys.path.insert(0, str(CODIGO))

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

SEED = 42


class Checker:
    """Registramos comprobaciones y terminamos con código 1 si alguna falla."""

    def __init__(self, title):
        self.title = title
        self.results = []
        print(f"=== {title} ===", flush=True)

    def check(self, name, condition, detail=""):
        ok = bool(condition)
        self.results.append((name, ok))
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
        return ok

    def info(self, message):
        print(f"INFO {message}", flush=True)

    def finish(self):
        failed = [n for n, ok in self.results if not ok]
        print(f"--- {self.title}: {len(self.results) - len(failed)}/{len(self.results)} PASS"
              + (f"; FAIL: {failed}" if failed else ""), flush=True)
        sys.exit(1 if failed else 0)


def output_dir() -> Path:
    """Carpeta para figuras y tablas: `XAI_CHECK_OUTPUT` o `tests/output` (ignorada por git)."""
    path = Path(os.environ.get("XAI_CHECK_OUTPUT", Path(__file__).resolve().parent / "output"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_cleanup(name):
    # No escribimos __pycache__ dentro de dataset_analysis (no es nuestro).
    sys.dont_write_bytecode = True
    path = CODIGO / "dataset_analysis" / name / "cleanup.py"
    spec = importlib.util.spec_from_file_location(f"{name}_cleanup", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_cmc_train():
    """Cargamos CMC limpio, separamos TRAIN como `cleanup.py` (80/20 estratificado, SEED 42) y preprocesamos.

    Solo devolvemos TRAIN: estas comprobaciones nunca tocan la partición de test.
    """
    from sklearn.model_selection import train_test_split

    cleanup = _load_cleanup("cmc")
    data = pd.read_csv(cleanup.CLEANED_PATH)
    train, _ = train_test_split(data, test_size=0.2, stratify=data[cleanup.CLEAN_TARGET], random_state=cleanup.SEED)
    ready = cleanup.CmcPreprocessor().fit(train).transform(train).reset_index(drop=True)
    original = [c for c in cleanup.CLEAN_COLUMNS if c != cleanup.CLEAN_TARGET]
    return ready, cleanup.CLEAN_TARGET, original


def load_boston_train():
    """Cargamos Boston limpio y nos quedamos con TRAIN de `split_train_val_test` (80/10/10), preprocesado."""
    cleanup = _load_cleanup("boston")
    data = pd.read_csv(cleanup.CLEANED_PATH)
    train, _, _ = cleanup.split_train_val_test(data)
    ready = cleanup.BostonPreprocessor().fit(train).transform(train).reset_index(drop=True)
    original = [c for c in data.columns if c != cleanup.TARGET]
    return ready, cleanup.TARGET, original


def fit_refined_without_mpi(model, data: pd.DataFrame):
    """Ajustamos REFINED sin `mpirun` (no está instalado): mismo MDS y asignación inicial, sin *hill climbing*.

    Replicamos `REFINED._fitAlg` (refined.py) hasta `Assign_features_to_pixels` y convertimos el mapa
    como `mpiHill_UF.py` con 0 iteraciones. El código de `transform` que usamos después es el de TINTOlib.
    """
    import inspect

    from sklearn.manifold import MDS
    from TINTOlib.utils import Toolbox

    x = data.iloc[:, :-1]
    x = pd.DataFrame(model.transformer.fit_transform(x), columns=x.columns)
    values = x.values
    n_features = values.shape[1]
    side = math.ceil(math.sqrt(n_features))
    kwargs = {"n_components": 2, "random_state": model.random_seed}
    if "init" in inspect.signature(MDS).parameters:
        kwargs["init"] = "random"
    xy = MDS(**kwargs).fit_transform(values.T)
    img = Toolbox.Assign_features_to_pixels(Toolbox.two_d_eq(xy, n_features), side)
    map_in_int = np.char.strip(img.astype(str), "F").astype(int)
    coords = np.array([[item[0] for item in np.where(map_in_int == ii)] for ii in range(n_features)])
    model.gene_names_MDS, model.coords_MDS, model.map_in_int_MDS = list(range(n_features)), coords, map_in_int
    model._build_features_mapping(x.columns, coords)
    model._fitted = True
    return model


def fit_tintolib_models(data: pd.DataFrame, fmt: str = "png", native: bool = False):
    """Ajustamos las configuraciones que probamos, todas sobre TRAIN.

    `tinto_joel` replica la de Joel (pixels=8, zoom=4, blur maximum); las demás cubren blur mean,
    sin blur, IGTD con celdas vacías y REFINED. Con `native=True` añadimos TINTO de Joel y REFINED con `zoom=1`
    (la rejilla nativa que usan los notebooks).
    """
    from TINTOlib.igtd import IGTD
    from TINTOlib.refined import REFINED
    from TINTOlib.tinto import TINTO

    side = math.ceil(math.sqrt(data.shape[1] - 1))
    models = {
        "tinto_joel": TINTO(problem="classification", blur=True, option="maximum", pixels=8, zoom=4,
                            random_seed=SEED, format=fmt),
        "tinto_mean": TINTO(problem="classification", blur=True, option="mean", pixels=12, distance=1, steps=2,
                            zoom=2, random_seed=SEED, format=fmt),
        "tinto_noblur": TINTO(problem="classification", blur=False, pixels=20, zoom=2, random_seed=SEED, format=fmt),
        "igtd": IGTD(problem="classification", scale=[side, side], max_step=2000, val_step=200, zoom=3,
                     random_seed=SEED, format=fmt),
        "refined": REFINED(problem="classification", zoom=4, random_seed=SEED, format=fmt),
    }
    if native:
        models["tinto_native"] = TINTO(problem="classification", blur=True, option="maximum", pixels=8, zoom=1,
                                       random_seed=SEED, format=fmt)
        models["refined_native"] = REFINED(problem="classification", zoom=1, random_seed=SEED, format=fmt)
    for name, model in models.items():
        if name.startswith("refined"):
            fit_refined_without_mpi(model, data)
        else:
            model.fit(data)
    return models


def make_cnn(in_channels: int, image_shape, n_outputs: int, width: int = 8, seed: int = SEED):
    """CNN pequeña con pesos aleatorios: stem 3x3, bloque 3x3 (stride 2 si la imagen es >= 16) y cabeza flatten.

    Sigue la forma de TabCNN-C a escala reducida; los ReLU no son *inplace* ni se reutilizan (Captum).
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)
    stride = 2 if min(image_shape) >= 16 else 1
    h, w = (math.ceil(s / stride) for s in image_shape)

    class SmallCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv2d(in_channels, width, 3, padding=1)
            self.act1 = nn.ReLU()
            self.block = nn.Conv2d(width, width, 3, stride=stride, padding=1)
            self.act2 = nn.ReLU()
            self.flatten = nn.Flatten()
            self.fc1 = nn.Linear(width * h * w, 16)
            self.act3 = nn.ReLU()
            self.fc2 = nn.Linear(16, n_outputs)

        def forward(self, x):
            x = self.act2(self.block(self.act1(self.stem(x))))
            return self.fc2(self.act3(self.fc1(self.flatten(x))))

    return SmallCNN().eval()
