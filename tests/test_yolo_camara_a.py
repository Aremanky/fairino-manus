"""
YOLO también en la cámara A (la de la mesa), sin robot, sin cámaras y sin MuJoCo:

    python -m pytest tests/test_yolo_camara_a.py -q

  · config: el YOLO va en la cabeza y en la A.
  · El detector de la A numera sus herramientas aparte (desde 700) y dice de qué cámara son.
  · camara_a.herramienta_de_a: la de la A que es la misma que la de la cabeza (clase, sitio, estable, reciente).
  · Tarea: la herramienta del YOLO se coge con la medida de la A si la A ve la misma; si no cuadra (otra clase,
    lejos, sin mango cuando la cabeza sí lo ve), con la de la cabeza.
"""
import os
import sys
import time

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "tests"))

import config                                                        # noqa: E402
from skill_shield.autonomo import tarea as TA                        # noqa: E402
from skill_shield.autonomo.camara_a import herramienta_de_a          # noqa: E402
from skill_shield.autonomo.herramientas_yolo import DetectorYOLO     # noqa: E402

G = {k: getattr(config, k) for k in dir(config) if k.isupper()}
GA = dict(G, AUTONOMO_TAREA_MOVER_MANO=False, AUTONOMO_CAM_A=True, AUTONOMO_CAM_A_OBLIGATORIA=False)
T_A = np.eye(4)
T_A[:3, 3] = [0.35, -0.95, 0.15]
HERR = np.array([0.35, -0.45, -0.15])


def _T(p):
    T = np.eye(4)
    T[:3, 3] = p
    return T


def _herr(p, id_=500, clase="martillo", estable=True, edad=0.0, con_mango=True):
    return dict(id=id_, nombre=clase.capitalize(), tipo="herramienta", fuente="yolo", clase=clase, estable=estable,
                edad_s=edad, con_mango=con_mango, caja=[0.12, 0.02, 0.015], T_mundo=_T(p).tolist(),
                T_caja_mundo=_T(np.asarray(p) + [0.04, 0, 0]).tolist())


def _lista(p):
    return [_herr(p), dict(id=21, nombre="Punto de uso", tipo="punto_uso", estable=True,
                           T_mundo=_T([0.20, -0.40, -0.10]).tolist()),
            dict(id=22, nombre="Punto de dejada", tipo="punto_dejada", estable=True,
                 T_mundo=_T([0.15, -0.45, -0.15]).tolist())]


def test_config_yolo_en_las_dos_camaras():
    assert "a" in tuple(config.AUTONOMO_YOLO_ROLES) and "cabeza" in tuple(config.AUTONOMO_YOLO_ROLES)


def test_ids_y_camara_del_detector():
    class Falso:
        def inferir(self, img):
            return []
    g = dict(CALIB_ROBOT_ARCHIVO="/no/existe.json")
    cab = DetectorYOLO(g, "/tmp", modelo=Falso(), hilo=False)
    a = DetectorYOLO(g, "/tmp", modelo=Falso(), hilo=False, rol="a")
    assert cab._sig == 500 and a._sig == 700 and a.rol == "a" and cab.rol == "cabeza"


def test_herramienta_de_a():
    ref = _herr(HERR)
    lista = [_herr(HERR + [0.2, 0, 0], 701), _herr(HERR + [0.02, 0.01, 0], 702),
             _herr(HERR + [0.01, 0, 0], 703, estable=False), _herr(HERR, 704, clase="alicates")]
    assert herramienta_de_a(lista, ref, 0.10)["id"] == 702
    assert herramienta_de_a(lista, ref, 0.01) is None                         # la estable más cercana, a 2,2 cm
    assert herramienta_de_a([_herr(HERR, 705, edad=1.0)], ref, 0.10, edad_max=0.5) is None    # vieja
    assert herramienta_de_a([_herr(HERR, 706, clase="alicates")], ref, 0.10) is None          # otra clase
    assert herramienta_de_a([], ref, 0.10) is None and herramienta_de_a(lista, None, 0.10) is None
    pel = dict(id=105, tipo="pelota", estable=True, edad_s=0.0, T_mundo=_T(HERR).tolist())
    assert herramienta_de_a([pel], ref, 0.10) is None                                       # solo las del YOLO
    lista2 = [_herr(HERR + [0.03, 0, 0], 7), _herr(HERR + [0.005, 0, 0], 8)]
    assert herramienta_de_a(lista2, ref, 0.10, id_pref=7)["id"] == 7


class _PlanFalso:
    """Para ver con qué medida se planifica (el plan en sí no hace falta: falla enseguida)."""
    avisos = []

    def poner_mapa(self, *a, **k):
        raise TA.ErrorPlan("solo se mira la medida")


def _orden(ctx, g=GA):
    t = TA.Tarea(g, ".", None, simulacro=True, fabrica_planificador=_PlanFalso)
    q = np.radians([93.0, -17.0, 53.0, 43.0, 105.0, 25.0])
    t.orden({"tarea": dict(accion="planificar", id="p1")}, lambda: dict(ctx, q_real=q))
    t0 = time.monotonic()
    while t.estado == "planificando" and time.monotonic() - t0 < 10:
        time.sleep(0.02)
        t.paso(0.0, q, False)
    return t


def test_la_herramienta_se_mide_con_la_a():
    da = np.array([0.02, -0.01, 0.0])
    t = _orden(dict(herramientas=_lista(HERR), objetivo_id=500, mapa=None,
                    herramientas_a=[_herr(HERR + da, 701)], T_mundo_cam_a=T_A))
    assert t._fuente_herr == "a" and t.estado_web()["fuente_herramienta"] == "a"
    assert np.allclose(t._datos_plan["T"][0][:3, 3], HERR + da)
    assert np.allclose(t._datos_plan["geo"]["T_caja"][:3, 3], HERR + da + [0.04, 0, 0])


def test_si_la_a_no_cuadra_usa_la_cabeza():
    casos = [[_herr(HERR + [0.25, 0, 0], 701)],                           # lejos
             [_herr(HERR, 701, clase="alicates")],                         # otra clase
             [_herr(HERR + [0.01, 0, 0], 701, con_mango=False)],           # la cabeza ve el mango y la A no
             []]                                                           # la A no ve nada
    for lista_a in casos:
        t = _orden(dict(herramientas=_lista(HERR), objetivo_id=500, mapa=None,
                        herramientas_a=lista_a, T_mundo_cam_a=T_A))
        assert t._fuente_herr == "cabeza", lista_a
        assert np.allclose(t._datos_plan["T"][0][:3, 3], HERR)


def test_sin_la_opcion_usa_la_cabeza():
    t = _orden(dict(herramientas=_lista(HERR), objetivo_id=500, mapa=None,
                    herramientas_a=[_herr(HERR + [0.02, 0, 0], 701)], T_mundo_cam_a=T_A),
               g=dict(GA, AUTONOMO_CAM_A_PARA_HERRAMIENTAS=False))
    assert t._fuente_herr == "cabeza" and np.allclose(t._datos_plan["T"][0][:3, 3], HERR)
