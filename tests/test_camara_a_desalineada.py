"""
La cámara A descalibrada: lo que pasaba en la sala el 2-dic, sin robot ni cámaras:

    python -m pytest tests/test_camara_a_desalineada.py -q

La A (fija en la mesa) ponía la pelota 7 cm desplazada respecto a la cabeza, 6,3 cm por debajo de la mesa, y el
planificador no encontraba cómo llegar («la mano tocaría la mesa»). Los números son los de los
plan_fallido_20261202_*.npz. Ahora:
  · camara_a.AlineacionA compara lo que ven las dos y dice si la A está desalineada;
  · la tarea no usa una pelota de la A que no está apoyada en la mesa que ve la cabeza, ni nada de una A
    desalineada, y dice qué hacer;
  · el mapa no funde la profundidad de una A desalineada;
  · el vídeo HD de la web se hace en su propio hilo (la cámara no baja de fps por él).
"""
import json
import os
import sys
import threading
import time
import types

import cv2
import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

import config                                                        # noqa: E402
from skill_shield.autonomo import tarea as TA                        # noqa: E402
from skill_shield.autonomo import mapa as MAPA                       # noqa: E402

G = {k: getattr(config, k) for k in dir(config) if k.isupper()}
GA = dict(G, AUTONOMO_TAREA_MOVER_MANO=False, AUTONOMO_CAM_A=True, AUTONOMO_CAM_A_OBLIGATORIA=True)
# ── el caso real del 2-dic ──
CAB = np.array([0.4796, -0.8318, 0.1462])            # la pelota según la cabeza
MESA = 0.126                                         # la mesa debajo de la pelota, según la cabeza
A_MAL = np.array([0.5228, -0.8135, 0.0946])          # la misma pelota según la A: 7,0 cm de la cabeza
T_A = np.array([[-0.5005, 0.63702, -0.58627, 0.75142],
                [0.84595, 0.2159, -0.4876, -0.63611],
                [-0.18403, -0.74, -0.64694, 0.42397],
                [0.0, 0.0, 0.0, 1.0]])
DEJADA = [-0.09, -0.87, 0.38]


def _T(p):
    T = np.eye(4)
    T[:3, 3] = p
    return T


def _pel(p, id_=100, apoyo=None, nombre="Pelota roja", estable=True, edad=0.0):
    return dict(id=id_, nombre=nombre, tipo="pelota", estable=estable, edad_s=edad, diametro_m=0.065,
                distancia_m=0.5, apoyo_z=apoyo, T_mundo=_T(p).tolist())


def _marca(tipo, p, id_):
    return dict(id=id_, nombre=tipo, tipo=tipo, estable=True, edad_s=0.0, T_mundo=_T(p).tolist())


def _yolo(clase, p, id_):
    return dict(id=id_, nombre=clase, tipo="herramienta", fuente="yolo", camara="cabeza", clase=clase,
                confianza=0.9, con_mango=False, mango_edad_s=None, estable=True, edad_s=0.0, n=10, estereo=True,
                distancia_m=0.6, temblor_mm=2.0, T_cam=_T(p).tolist(), T_mundo=_T(np.add(p, [0, 0, 0.01])).tolist(),
                T_caja_mundo=_T(p).tolist(), caja=[0.1, 0.03, 0.02])


# ── vigilancia de la alineación A ↔ cabeza ─────────────────────────────────────────────────
def test_pares_solo_de_lo_mismo():
    from skill_shield.autonomo.camara_a import pares_cabeza_a
    cab = [_marca("punto_dejada", [0.0, -0.9, 0.38], 22), _pel(CAB), _yolo("taladro", [0.3, -0.7, 0.15], 500)]
    a = [_marca("punto_dejada", [0.0, -0.6, 0.38], 22),                 # mismo marcador 30 cm lejos: vale (id)
         _pel(CAB + [0.02, 0, 0], 105, nombre="Pelota azul"),           # otra pelota: no
         _yolo("destornillador", [0.31, -0.7, 0.15], 700),               # otra clase: no
         _yolo("taladro", [0.33, -0.7, 0.15], 701)]                      # misma clase, 3 cm (caja): sí
    pares = pares_cabeza_a(cab, a)
    assert sorted(p[0] for p in pares) == ["marcador", "yolo"]
    d = {p[0]: p[2] - p[1] for p in pares}
    assert np.allclose(d["marcador"], [0, 0.3, 0]) and np.allclose(d["yolo"], [0.03, 0, 0])
    a_viejas = [_pel(CAB, 105, edad=0.9), _pel(CAB, 106, estable=False)]
    assert pares_cabeza_a([_pel(CAB)], a_viejas) == []                    # ni viejas ni sin estabilizar


def test_alineacion_ve_la_a_del_2dic():
    from skill_shield.autonomo.camara_a import AlineacionA
    al = AlineacionA()
    for k in range(10):
        al.actualizar([_pel(CAB, apoyo=MESA)], [_pel(A_MAL, 105)], ahora=100.0 + 0.25 * k)
    e = al.estado()
    assert e["estado"] == "desalineada", e
    assert abs(e["dif_m"] - 0.0697) < 0.001                               # (0.0432, 0.0183, −0.0516) a mano
    assert e["delta"][2] < -0.05                                         # casi todo hacia abajo


def test_alineacion_bien_calibrada_no_avisa_y_pocas_no_deciden():
    from skill_shield.autonomo.camara_a import AlineacionA
    rng = np.random.default_rng(1)
    al = AlineacionA()
    for k in range(3):
        al.actualizar([_pel(CAB)], [_pel(CAB + [0.01, -0.005, 0.008], 105)], ahora=100.0 + 0.25 * k)
    assert al.estado()["estado"] == "sin_datos"                          # 3 medidas: aún no decide
    for k in range(3, 20):
        ruido = rng.normal(0, 0.004, 3)
        al.actualizar([_pel(CAB)], [_pel(CAB + [0.01, -0.005, 0.008] + ruido, 105)], ahora=100.0 + 0.25 * k)
    assert al.estado()["estado"] == "ok", al.estado()


def test_alineacion_vuelve_a_ok_al_recalibrar():
    from skill_shield.autonomo.camara_a import AlineacionA
    al = AlineacionA(ventana_s=20.0)
    for k in range(20):
        al.actualizar([_pel(CAB)], [_pel(A_MAL, 105)], ahora=100.0 + 0.25 * k)
    assert al.estado()["estado"] == "desalineada"
    for k in range(10):                                                  # 30 s después, ya recalibrada
        al.actualizar([_pel(CAB)], [_pel(CAB + [0.005, 0, 0.005], 105)], ahora=130.0 + 0.25 * k)
    assert al.estado()["estado"] == "ok", al.estado()


# ── la tarea ─────────────────────────────────────────────────────────────────────────────────
class _PlanFalso:
    avisos = []

    def poner_mapa(self, *a, **k):
        raise TA.ErrorPlan("solo se mira la medida")


def _orden(ctx, g=GA):
    t = TA.Tarea(g, ".", None, simulacro=True, fabrica_planificador=_PlanFalso)
    q = np.array([2.37365, -0.98611, 1.45735, -0.04362, 1.68424, 0.86394])      # la postura del 2-dic
    t.orden({"tarea": dict(accion="planificar", id="p1")}, lambda: dict(ctx, q_real=q))
    t0 = time.monotonic()
    while t.estado == "planificando" and time.monotonic() - t0 < 10:
        time.sleep(0.02)
        t.paso(0.0, q, False)
    return t


def _ctx(pel_a, **extra):
    return dict(herramientas=[_pel(CAB, apoyo=MESA), _marca("punto_dejada", DEJADA, 22)], objetivo_id=100,
                mapa=None, herramientas_a=[pel_a], T_mundo_cam_a=T_A, **extra)


def _centro_planificado(t):
    assert t._datos_plan is not None, t.texto
    return np.asarray(t._datos_plan["T"][0], float)[:3, 3]


def test_tarea_no_planifica_con_la_pelota_de_la_a_bajo_la_mesa():
    t = _orden(_ctx(_pel(A_MAL, 105, apoyo=0.0592)))
    assert t.estado == "error"
    assert "descalibrada" in t.texto and "--camara a" in t.texto, t.texto
    assert "solo se mira la medida" not in t.texto                       # ni lo ha intentado con la medida mala


def test_tarea_sin_a_obligatoria_coge_la_de_la_cabeza():
    t = _orden(_ctx(_pel(A_MAL, 105, apoyo=0.0592)), g=dict(GA, AUTONOMO_CAM_A_OBLIGATORIA=False))
    c = _centro_planificado(t)
    assert np.linalg.norm(c - CAB) < 0.005 and np.linalg.norm(c - A_MAL) > 0.06, c


def test_tarea_usa_la_a_si_la_pone_sobre_la_mesa():
    bien = np.array([CAB[0] + 0.03, CAB[1], MESA + 0.0325 + 0.005])      # 3 cm al lado y apoyada (mesa + radio)
    c = _centro_planificado(_orden(_ctx(_pel(bien, 105, apoyo=0.118))))
    assert np.linalg.norm(c - bien) < 0.005, c


def test_tarea_no_usa_una_a_desalineada():
    bien = np.array([CAB[0] + 0.03, CAB[1], MESA + 0.0325 + 0.005])
    al = dict(estado="desalineada", n=40, dif_m=0.0697, delta=[0.0432, 0.0183, -0.0516],
              texto="DESALINEADA: pone las cosas a 7.0 cm de la cabeza (x +4.3, y +1.8, z -5.2 cm; 40 medidas de "
                    "pelota)")
    t = _orden(_ctx(_pel(bien, 105, apoyo=0.118), alineacion_a=al))
    assert t.estado == "error" and "DESALINEADA" in t.texto and "--camara a" in t.texto, t.texto
    t = _orden(_ctx(_pel(bien, 105, apoyo=0.118), alineacion_a=al), g=dict(GA, AUTONOMO_CAM_A_OBLIGATORIA=False))
    assert np.linalg.norm(_centro_planificado(t) - CAB) < 0.005


# ── el mapa ──────────────────────────────────────────────────────────────────────────────────
def test_lectura_del_aviso_de_desalineada():
    ahora = 1000.0
    msj = json.dumps(dict(congelar=False, a_desalineada=0.07)).encode()
    assert MAPA.a_desalineada(msj, ahora - 0.3, ahora) == 0.07
    assert MAPA.a_desalineada(json.dumps(dict(congelar=False, a_desalineada=None)).encode(), ahora, ahora) is None
    assert MAPA.a_desalineada(msj, ahora - 5.0, ahora) is None           # el modo ya no escribe: no bloquea para siempre
    assert MAPA.a_desalineada(b"{roto", ahora, ahora) is None
    assert MAPA.a_desalineada(None, None, ahora) is None


class _CanalFijo:
    def __init__(self, datos):
        self.datos, self.lecturas = datos, []

    def leer(self, solo_nuevo=False):
        self.lecturas.append(solo_nuevo)
        return self.datos, time.monotonic()


def test_el_mapa_no_funde_la_a_desalineada():
    prof = _CanalFijo(b"profundidad de la A")
    yo = types.SimpleNamespace(canal_prof_a=prof, t_a=None, aviso_a=None, edad_max_a=0.5,
                               canal_congelar=_CanalFijo(json.dumps(dict(a_desalineada=0.07)).encode()))
    assert MAPA.ConstructorMapa._fundir_a(yo, None, None, None) is False
    assert "desalineada 7 cm" in yo.aviso_a
    assert prof.lecturas == [True]                                       # su imagen se descarta (no se acumula)


# ── vídeo HD de la web en su hilo ────────────────────────────────────────────────────────────
class _CanalLento:
    capacidad = 2 << 20

    def __init__(self):
        self.soltar, self.llego, self.datos = threading.Event(), threading.Event(), []

    def escribir(self, b):
        self.soltar.wait(5.0)
        self.datos.append(b)
        self.llego.set()


def test_el_video_hd_no_frena_el_bucle_de_la_camara():
    from skill_shield.autonomo.camara import PublicadorWeb
    canal = _CanalLento()
    pub = PublicadorWeb(canal, 80, 1280)
    try:
        hd = np.zeros((1014, 1352, 3), np.uint8)
        limpia = np.zeros((480, 640, 3), np.uint8)
        pintada = limpia.copy()
        cv2.rectangle(pintada, (100, 100), (300, 300), (0, 255, 0), -1)
        t0 = time.perf_counter()
        pub.dar(hd, limpia, pintada)
        assert time.perf_counter() - t0 < 0.5                              # no espera a componer ni a escribir
        canal.soltar.set()
        assert canal.llego.wait(5.0)
        web = cv2.imdecode(np.frombuffer(canal.datos[-1], np.uint8), cv2.IMREAD_COLOR)
        assert web.shape == (960, 1280, 3)
        assert web[400, 400, 1] > 200 and web[100, 1000, 1] < 30            # lo pintado (200 px → 400) y lo demás
    finally:
        pub.parar()


# ── la píldora de la web ─────────────────────────────────────────────────────────────────────
def test_la_web_avisa_de_la_a_desalineada():
    from skill_shield.autonomo.modo import _calib_con_a
    cal = dict(estado="ok", texto="error 1.3 mm")
    mal = dict(estado="desalineada", n=40, dif_m=0.0697, delta=[0.0432, 0.0183, -0.0516], texto="DESALINEADA: …")
    c = _calib_con_a(cal, mal)
    assert c["estado"] == "aviso" and "DESALINEADA 7 cm" in c["texto"]
    assert cal == dict(estado="ok", texto="error 1.3 mm")                 # no cambia la original
    assert _calib_con_a(cal, dict(estado="sin_datos", n=2, dif_m=None, delta=None, texto="…")) == cal
    assert _calib_con_a(cal, dict(estado="ok", n=40, dif_m=0.012, delta=[0.01, 0, 0.006], texto="…"))["estado"] == "ok"


# ── el primer plan, mientras se prepara cuRobo ──────────────────────────────────────────────
def test_si_aun_se_prepara_el_planificador_lo_dice():
    t = TA.Tarea(GA, ".", None, simulacro=True, fabrica_planificador=_PlanFalso)
    t._precalentando = True                                              # como recién arrancado el modo autónomo
    bien = np.array([CAB[0] + 0.03, CAB[1], MESA + 0.0325 + 0.005])
    q = np.array([2.37365, -0.98611, 1.45735, -0.04362, 1.68424, 0.86394])
    t.orden({"tarea": dict(accion="planificar", id="p1")}, lambda: dict(_ctx(_pel(bien, 105, apoyo=0.118)), q_real=q))
    assert "preparar el planificador" in t.texto, t.texto                 # 1-2 min la 1ª vez: que no parezca colgado
