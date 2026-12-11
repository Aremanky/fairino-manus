"""Cápsulas de colisión ajustadas a las mallas del gemelo (skill_shield/teleop_fr5/capsulas_mallas.py) y la
postura de reposo. Sin hardware ni MuJoCo (las mallas se leen del MJCF con numpy).

· El archivo de caché del repo (fairino_mjcf_capsulas.json) es el del MJCF de ahora: si alguien cambia el MJCF o las
  mallas, se recalcula solo al arrancar; esta prueba avisa para subir el nuevo.
· Las cápsulas cubren TODOS los puntos de las mallas de cada eslabón (y la mano en posturas al azar).
· Con la FK, cada eslabón real cae dentro de sus cápsulas en cualquier postura.
· Lo que se arregla: la cápsula vieja del brazo dejaba fuera casi todo el brazo y daba por libre una postura con el
  brazo pegado a la columna (la de las pruebas de la calibración).
· La postura de reposo no choca y guarda holgura con el soporte."""
import json
import math

import numpy as np
import pytest

import config as cfg
from skill_shield.teleop_fr5 import capsulas_mallas as CM
from skill_shield.teleop_fr5.cinematica import cargar_cadena
from skill_shield.teleop_fr5.ik_teleop import ControlIKFR5, ModeloColision, ParametrosIK, entorno_soporte_hombros

RUTA = cfg.RUTA_XML


@pytest.fixture(scope="module")
def cadena():
    return cargar_cadena(RUTA, verbose=False)


@pytest.fixture(scope="module")
def muestras():
    return CM._Muestras(RUTA)


def test_la_cache_del_repo_es_la_del_mjcf_de_ahora():
    with open(CM.ruta_cache(RUTA), encoding="utf-8") as f:
        datos = json.load(f)
    assert datos["version"] == CM.VERSION
    assert datos["clave"] == CM.clave(RUTA), ("el MJCF o sus mallas han cambiado: "
                                              "python -m skill_shield.teleop_fr5.capsulas_mallas y subid el .json")


def test_cubren_todas_las_mallas(muestras):
    piezas = CM.capsulas_de(RUTA)
    por_cuerpo = {}
    with open(CM.ruta_cache(RUTA), encoding="utf-8") as f:
        for p in json.load(f)["piezas"]:
            por_cuerpo.setdefault(p["cuerpo"], []).append((np.array(p["a"]), np.array(p["b"]), p["r"]))
    assert len(piezas) == sum(len(v) for v in por_cuerpo.values())
    for _, cuerpo, _ in CM.PIEZAS:
        P = muestras.cuerpo(cuerpo)
        fuera = np.min([CM.fuera(P, a, b, r) for a, b, r in por_cuerpo[cuerpo]], axis=0)
        assert fuera.max() <= 0.001, f"{cuerpo}: {fuera.max() * 1000:.1f} mm fuera"
    rangos = muestras.rangos_mano()
    rng = np.random.default_rng(11)
    for _ in range(6):                                   # posturas de la mano que no se usaron al ajustar
        P = muestras.mano({n: float(rng.uniform(*r)) for n, r in rangos.items()})
        # (con lo de la muñeca —brida intermedia y cámara, 10-dic— en sus propias cápsulas)
        fuera = np.min([CM.fuera(P, a, b, r) for a, b, r in por_cuerpo["mano"] + por_cuerpo.get("mano_muneca", [])],
                       axis=0)
        assert fuera.max() <= 0.012, f"mano: {fuera.max() * 1000:.1f} mm fuera"   # < MARGEN_MALLAS


def test_cada_eslabon_dentro_de_sus_capsulas_en_cualquier_postura(cadena, muestras):
    col = ModeloColision(cadena)
    assert col.ajustadas and col.margen_mallas == pytest.approx(ModeloColision.MARGEN_MALLAS)
    marco = {c: m for _, c, m in CM.PIEZAS}
    nombre = {c: n for n, c, _ in CM.PIEZAS}
    rng = np.random.default_rng(5)
    for _ in range(10):
        q = rng.uniform(cadena.limites[:, 0], cadena.limites[:, 1])
        m = cadena.fk_marcos(q)
        caps = ModeloColision.por_nombre(col.capsulas(q, m))
        for cuerpo, i in marco.items():
            T = cadena.T_base if i < 0 else m[i]
            P = muestras.cuerpo(cuerpo) @ T[:3, :3].T + T[:3, 3]
            fuera = np.min([CM.fuera(P, c.a, c.b, c.r) for c in caps[nombre[cuerpo]]], axis=0)
            assert fuera.max() <= -col.margen_mallas + 0.001, cuerpo   # y con el margen entero
        assert all(c.k == CM.MARCO_MANO for c in caps["mano"])     # la jacobiana de la mano, la de wrist3


def test_la_capsula_vieja_del_brazo_dejaba_fuera_el_brazo(cadena, muestras):
    ent = entorno_soporte_hombros()
    viejo, nuevo = ModeloColision(cadena, ent, ajustadas=False), ModeloColision(cadena, ent)
    q = np.radians([-26.1, -27.7, 56.4, 43.0, 105.0, 25.0])      # la de antes de las pruebas de la calibración
    m = cadena.fk_marcos(q)
    P = muestras.cuerpo("upperarm_Link") @ m[1][:3, :3].T + m[1][:3, 3]
    col = ent.capsulas[0]
    pegado = float(np.min(CM.fuera(P, col.a, col.b, col.r)))
    assert pegado < 0.0                                          # el brazo de verdad, dentro de la columna
    assert not [x for x in viejo.colisiones(q) if "mano" not in x[:2]]      # las viejas no lo veían
    assert ("brazo", "columna") in [x[:2] for x in nuevo.colisiones(q)]
    brazo = next(c for c in viejo.capsulas(q, m) if c.nombre == "brazo")
    assert np.mean(CM.fuera(P, brazo.a, brazo.b, brazo.r) > 0) > 0.9  # >90 % del brazo fuera de su cápsula vieja


def test_reposo_sin_choques_con_holgura_y_humano(cadena, muestras):
    from scipy.spatial import cKDTree

    from skill_shield.autonomo.choque_mano import ChoqueManoBrazo, nubes_mjcf
    q = np.asarray(cfg.POSICION_STANDBY_BRAZO, float)[:6]
    ent = entorno_soporte_hombros()
    assert ModeloColision(cadena, ent).libre(q)
    assert ModeloColision(cadena, ent, margen=0.035).libre(q)   # y con 2 cm más de holgura
    ctl = ControlIKFR5(cadena, ModeloColision(cadena, ent), ParametrosIK())
    assert ctl.en_limites(q) and ctl._valida(q)[0]
    ch = ChoqueManoBrazo(cadena, RUTA, 0.05)
    assert ch.distancia(q)[0] >= 0.05                            # la mano, lejos del giro del J4
    sop = cKDTree(nubes_mjcf(RUTA, 0.006)["soporte"])
    m = cadena.fk_marcos(q)
    for cuerpo, i in (("upperarm_Link", 1), ("forearm_Link", 2), ("wrist1_Link", 3)):
        P = muestras.cuerpo(cuerpo) @ m[i][:3, :3].T + m[i][:3, 3]
        assert sop.query(P)[0].min() > 0.05, cuerpo
    assert sop.query(ch.mano @ m[5][:3, :3].T + m[5][:3, 3])[0].min() > 0.05


def test_con_algo_en_la_mano_suma_la_capsula_recta(cadena):
    """La calibración sube R_MANO por el tablero (al explorar aún no se sabe dónde va): con las ajustadas, esa
    cápsula recta brida → punta de los dedos se añade a las de la mano, como estaba."""
    from skill_shield.autonomo.mapa import modelo_colision
    q = np.radians([93.0, -17.0, 53.0, 43.0, 105.0, 25.0])
    normal = ModeloColision(cadena).capsulas(q)
    assert all(c.r < cfg.CALIB_AUTO_RADIO_MANO for c in normal)
    col = modelo_colision(cadena, cfg, radio_mano=cfg.CALIB_AUTO_RADIO_MANO)
    caps = col.capsulas(q)
    assert col.ajustadas and len(caps) == len(normal) + 1
    extra = caps[-1]
    m = cadena.fk_marcos(q)
    assert extra.nombre == "mano" and extra.r == pytest.approx(cfg.CALIB_AUTO_RADIO_MANO)
    assert np.allclose(extra.a, m[5][:3, 3])


def test_sin_mjcf_las_de_siempre():
    from skill_shield.teleop_fr5.cinematica import CadenaFR5
    c = CadenaFR5.desde_dh()
    col = ModeloColision(c)
    assert not col.ajustadas
    assert [k.nombre for k in col.capsulas(np.zeros(6))] == ["base", "brazo", "antebrazo", "muneca", "mano"]
    assert math.isclose(col.capsulas(np.zeros(6))[-1].r, ModeloColision.R_MANO)
