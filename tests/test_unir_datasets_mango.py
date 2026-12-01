"""(30-nov, tarde) yolo_herramientas/unir_datasets.py: cada herramienta con su mango, imagen a imagen.

Una fuente sintética (sin imágenes de verdad: unir_datasets solo enlaza los archivos) con los casos que importan:
herramienta con su mango (entra), herramienta sin mango (fuera, train y val), clase de «sin_mango» sin mango (entra)
y con un mango puesto por el modelo (entra, sin ese mango), fondo (entra) y un mango que no cae en su herramienta
(fuera). Sin GPU ni ultralytics."""
import json
import os
import subprocess
import sys

import pytest

yaml = pytest.importorskip("yaml")
pytest.importorskip("cv2")

YH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "yolo_herramientas")
sys.path.insert(0, YH)
from comun import asignar_mangos, cargar_config, ids_sin_mango, instancias_de  # noqa: E402


def _rect(c, x0, y0, x1, y1):
    return f"{c} {x0} {y0} {x1} {y0} {x1} {y1} {x0} {y1}"


def _ids():
    cfg = cargar_config()
    return {n: i for i, n in enumerate(cfg["clases"])}, cfg


CASOS = {   # nombre: (parte, líneas)
    "a_destornillador_con_mango": ("train", lambda i: [_rect(i["destornillador"], .1, .1, .6, .2),
                                                      _rect(0, .1, .1, .25, .2)]),
    "b_amoladora_sin_mango": ("train", lambda i: [_rect(i["amoladora"], .3, .3, .7, .6)]),
    "c_flexometro": ("train", lambda i: [_rect(i["flexometro"], .3, .3, .5, .5)]),
    "d_flexometro_con_mango_puesto": ("train", lambda i: [_rect(i["flexometro"], .3, .3, .5, .5),
                                                         _rect(0, .32, .32, .4, .4)]),
    "e_fondo": ("train", lambda i: []),
    "f_mango_fuera_de_su_martillo": ("val", lambda i: [_rect(i["martillo"], .1, .1, .3, .2),
                                                      _rect(0, .6, .6, .8, .7)]),
    "g_dos_y_una_sin_mango": ("val", lambda i: [_rect(i["martillo"], .1, .1, .3, .2), _rect(0, .1, .1, .15, .2),
                                               _rect(i["alicates"], .5, .5, .7, .6)]),
}


@pytest.fixture()
def datos(tmp_path):
    ids, cfg = _ids()
    fu = tmp_path / "convertidos" / "sintetica"
    for nombre, (parte, lineas) in CASOS.items():
        (fu / "images" / parte).mkdir(parents=True, exist_ok=True)
        (fu / "labels" / parte).mkdir(parents=True, exist_ok=True)
        (fu / "images" / parte / f"{nombre}.jpg").write_bytes(b"jpg")
        (fu / "labels" / parte / f"{nombre}.txt").write_text("\n".join(lineas(ids)) + "\n")
    (fu / "info.json").write_text(json.dumps(dict(fuente="sintetica", clases=list(cfg["clases"]))))
    return tmp_path, ids


def _unir(datos_dir, *extra):
    env = dict(os.environ, HERRAMIENTAS_DATOS=str(datos_dir))
    r = subprocess.run([sys.executable, os.path.join(YH, "unir_datasets.py"), "--nombre", "prueba", *extra],
                       env=env, capture_output=True, text=True, cwd=YH)
    assert r.returncode == 0, r.stdout + r.stderr
    return os.path.join(str(datos_dir), "yolo", "prueba"), r.stdout


def _hay(dest, parte, nombre):
    return os.path.exists(os.path.join(dest, "labels", parte, nombre + ".txt"))


def test_cada_herramienta_con_su_mango(datos):
    d, ids = datos
    dest, salida = _unir(d)
    assert _hay(dest, "train", "a_destornillador_con_mango")
    assert not _hay(dest, "train", "b_amoladora_sin_mango")
    assert _hay(dest, "train", "c_flexometro") and _hay(dest, "train", "e_fondo")
    assert not _hay(dest, "val", "f_mango_fuera_de_su_martillo")
    assert not _hay(dest, "val", "g_dos_y_una_sin_mango")
    # al flexómetro se le quita el mango que le puso el modelo
    with open(os.path.join(dest, "labels", "train", "d_flexometro_con_mango_puesto.txt")) as f:
        clases = [int(l.split()[0]) for l in f if l.strip()]
    assert clases == [ids["flexometro"]]
    res = json.load(open(os.path.join(dest, "resumen.json")))
    assert res["imagenes_fuera_sin_mango"] == {"train": 1, "val": 2}
    assert res["fuera_sin_mango"]["amoladora"] == 1 and res["fuera_sin_mango"]["martillo"] == 2
    assert "amoladora" in salida and "sin_mango" in salida      # el aviso de la clase que se pierde


def test_sin_filtro_como_antes(datos):
    d, _ = datos
    dest, _ = _unir(d, "--sin-filtro-mango")
    for nombre, (parte, _) in CASOS.items():
        assert _hay(dest, parte, nombre)


def test_solo_val_para_evaluar(datos):
    d, _ = datos
    dest, _ = _unir(d, "--solo-val")
    y = yaml.safe_load(open(os.path.join(dest, "prueba.yaml")))
    assert y["train"] == "images/val" and y["val"] == "images/val"
    assert not os.path.exists(os.path.join(dest, "labels", "train"))


def test_asignar_mangos_y_clases_sin_mango():
    ids, cfg = _ids()
    sin = ids_sin_mango(cfg)
    assert ids["flexometro"] in sin and ids["destornillador"] not in sin
    inst = instancias_de([_rect(ids["destornillador"], .1, .1, .6, .2), _rect(0, .1, .1, .25, .2),
                          _rect(ids["taladro"], .5, .5, .9, .9), "3 0.1"])            # la última, inválida
    asignado, sin_m = asignar_mangos(inst, sin)
    assert asignado == {1: 0} and sin_m == [2]
