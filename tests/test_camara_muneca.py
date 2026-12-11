"""
Cámara de la MUÑECA (10-dic: la OAK-D «A» en la brida intermedia, entre el FR5 y la mano), sin robot ni cámaras:

    python -m pytest tests/test_camara_muneca.py -q

  · Gemelo: la brida, el soporte y la cámara cuelgan de mano_mount, la mano va 8 mm más lejos y la cámara está donde
    la pone el generador (113 mm del eje, lado del pulgar, mirando hacia los dedos).
  · Calibración «ojo en la mano»: las mismas cuentas que la de cabeza con las poses del robot invertidas recuperan
    T_brida_cam; se guarda y se lee; las posturas planificadas ven el tablero fijo y los dedos no lo tapan.
  · Proceso de la cámara: pose en cada imagen con la del brazo, mide solo quieta y olvida al moverse.
  · Tarea: con la cámara calibrada se acerca a mirar una vez por objetivo; la postura para mirar deja la cámara a
    la distancia pedida mirando al objetivo.
  · Zonas prohibidas J5-J6: las de config.py cubren lo que el gemelo dice que se acerca al giro del J4.
"""
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import pytest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

import config                                                        # noqa: E402
from skill_shield.autonomo import calibracion as C                   # noqa: E402
from skill_shield.autonomo import camara_muneca as CM                # noqa: E402
from skill_shield.teleop_fr5.cinematica import cargar_cadena         # noqa: E402

G = {k: getattr(config, k) for k in dir(config) if k.isupper()}
Q0 = np.radians([93.0, -17.0, 53.0, 43.0, 105.0, 25.0])


@pytest.fixture(scope="module")
def cadena():
    return cargar_cadena(config.RUTA_XML, verbose=False)


@pytest.fixture(scope="module")
def X_modelo():
    return CM.T_brida_cam_modelo(config.RUTA_XML)


def _T(rotvec, t):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rotvec, float).reshape(3, 1))[0]
    T[:3, 3] = t
    return T


# ── gemelo ───────────────────────────────────────────────────────────────────────────────────
def test_la_camara_esta_en_la_brida_donde_dice_el_generador(cadena, X_modelo):
    assert X_modelo is not None
    ang, r = CM.angulo_desde_eje(X_modelo)
    assert r == pytest.approx(0.113, abs=0.002)                       # en la lengüeta, a 113 mm del eje
    assert ang == pytest.approx(248.0, abs=1.0)                       # posición de tornillos más cerca del pulgar
    assert X_modelo[2, 3] == pytest.approx(0.102 + 0.008 + 0.0409, abs=0.003)   # delante de la brida del FR5
    assert X_modelo[:3, 2] @ np.array([0.0, 0.0, 1.0]) > 0.99        # mira hacia donde apuntan los dedos
    m = cadena.fk_marcos(np.zeros(6))
    assert (np.linalg.inv(m[5]) @ m[6])[2, 3] == pytest.approx(0.168, abs=1e-4)   # la mano, 8 mm más lejos


def test_nube_de_la_mano_con_la_camara_detras(cadena):
    from skill_shield.autonomo.choque_mano import ChoqueManoBrazo, nubes_mjcf
    n = nubes_mjcf(config.RUTA_XML, 0.006)
    C_ = n["mano_muneca"]
    assert len(C_) > 100 and np.allclose(n["mano"][-len(C_):], C_)
    ch = ChoqueManoBrazo(cadena, config.RUTA_XML, 0.05)
    assert ch.n_mano_muneca == len(C_)
    r = np.hypot(C_[:, 0], C_[:, 1])
    assert r.max() > 0.12                                             # la cámara sobresale de la mano


# ── calibración ojo en la mano ───────────────────────────────────────────────────────────────
def _muestras(cadena, X, Y, n=25, ruido_mm=0.4, ruido_deg=0.08, semilla=1):
    rng = np.random.default_rng(semilla)
    q0 = np.radians([93.0, -40.0, 75.0, 40.0, 100.0, 25.0])
    qs = [q0 + np.radians(rng.uniform(-15, 15, 6)) for _ in range(n)]
    Tc = []
    for q in qs:
        T = C.inv_T(cadena.fk_marcos(q)[5] @ X) @ Y
        Tc.append(_T(rng.normal(0, math.radians(ruido_deg), 3), rng.normal(0, ruido_mm / 1000, 3)) @ T)
    return qs, Tc


def test_calibracion_en_la_mano_recupera_la_camara(cadena, X_modelo):
    X = _T([0.01, -0.02, 0.015], [0.002, -0.003, 0.001]) @ X_modelo  # la de verdad, algo distinta del gemelo
    Y = _T([math.pi, 0.0, 0.4], [0.45, -0.40, -0.30])                 # el tablero en la mesa
    qs, Tc = _muestras(cadena, X, Y)
    P = C.puntos_tablero((7, 5), 0.030)
    res = C.calibrar(C.poses_robot(cadena, qs, en_mano=True), Tc, P)
    Xc = res["T_mundo_cam"]                                           # (con en_mano: T_brida_cam)
    assert np.linalg.norm(Xc[:3, 3] - X[:3, 3]) < 0.003
    assert C.angulo_R(Xc[:3, :3].T @ X[:3, :3]) < 0.5
    assert C.estimar_escala(C.poses_robot(cadena, qs, en_mano=True), Tc) == pytest.approx(1.0, abs=0.01)
    # sin invertir (como si fuera la de cabeza) no cuadra
    mal = C.calibrar(C.poses_robot(cadena, qs, en_mano=False), Tc, P)
    assert mal["error_medio_mm"] > 5 * res["error_medio_mm"]


def test_guardar_y_cargar_la_de_la_muneca(tmp_path, X_modelo):
    res = dict(T_mundo_cam=X_modelo, T_brida_tablero=np.eye(4), metodo="prueba", error_medio_mm=1.2,
               error_max_mm=2.0, otros_metodos={})
    ruta = str(tmp_path / "camara_muneca.json")
    C.guardar_muneca(ruta, res, mxid="X", K=np.eye(3), dist=np.zeros(5), ancho=640, alto=480,
                     tablero=dict(config.CALIB_MUNECA_TABLERO), n_muestras=20, usadas=range(18))
    d = C.cargar_muneca(ruta)
    assert np.allclose(d["T_brida_cam"], X_modelo) and d["T_mundo_cam"] is d["T_brida_cam"]
    T, fuente = CM.cargar_T_brida_cam(ruta, config.RUTA_XML)
    assert fuente == "calibrada" and np.allclose(T, X_modelo)
    T, fuente = CM.cargar_T_brida_cam(str(tmp_path / "no_esta.json"), config.RUTA_XML)
    assert fuente == "modelo" and np.allclose(T, X_modelo)
    assert CM.cargar_T_brida_cam(str(tmp_path / "no_esta.json"), config.RUTA_XML, con_modelo=False) == (None, None)


class _Libre:
    def libre(self, q):
        return True

    def camino_libre(self, a, b, v):
        return True


def test_posturas_en_la_mano_ven_el_tablero(cadena, X_modelo):
    Y = _T([math.pi, 0.0, 0.0], [0.0, 0.0, 0.0])
    q0 = np.radians([93.0, -40.0, 75.0, 40.0, 100.0, 25.0])
    Tcam0 = cadena.fk_marcos(q0)[5] @ X_modelo                        # el tablero, a 35 cm delante de la cámara
    Y[:3, 3] = Tcam0[:3, 3] + 0.35 * Tcam0[:3, 2] - Y[:3, :3] @ np.array([0.105, 0.075, 0.0])
    K = np.array([[980.0, 0, 676.0], [0, 980.0, 507.0], [0, 0, 1]])
    P = C.puntos_tablero((7, 5), 0.030)
    plan, info = C.planificar_posturas(q0, cadena, _Libre(), X_modelo, Y, K, 1352, 1014, P, n=8, candidatas=800,
                                       amplitud_deg=(15, 10, 10, 15, 15, 20), distancia=(0.2, 0.6), en_mano=True)
    assert info["elegidas"] >= 6
    for p in plan:
        if p["capturar"]:
            Tct = C.inv_T(cadena.fk_marcos(np.array(p["q"]))[5] @ X_modelo) @ Y
            assert C.tablero_en_imagen(Tct, K, 1352, 1014, P, z_min=0.2, z_max=0.6)[0]


def test_los_dedos_tapan_el_tablero():
    K = np.array([[600.0, 0, 320.0], [0, 600.0, 240.0], [0, 0, 1]])
    P = C.puntos_tablero((7, 5), 0.030)
    X = np.eye(4)                                                     # la cámara en el origen de la «brida»
    Tct = _T([0, 0, 0], [-0.105, -0.075, 0.40])                       # el tablero de frente, a 40 cm
    dedos = np.array([[0.0, 0.0, 0.15], [0.01, 0.0, 0.15]])           # justo delante, por el medio
    lejos = np.array([[0.30, 0.30, 0.15]])                            # fuera de la imagen del tablero
    assert C.tapado_por_la_mano(dedos, X, K, P)(Tct)
    assert not C.tapado_por_la_mano(lejos, X, K, P)(Tct)


def test_tablero_de_la_muneca_y_sus_marcadores():
    sys.path.insert(1, os.path.join(RAIZ, "calibraciones"))
    from calibrar_extrinseca import crear_tablero, detectar_tablero
    from skill_shield.autonomo.herramientas import ids_del_tablero
    t = config.CALIB_MUNECA_TABLERO
    board, det = crear_tablero(t["cuadros"], t["lado"], t["marcador"], t["diccionario"], t["primer_id"])
    ids = sorted(int(i) for i in board.getIds().ravel())
    assert ids == list(range(30, 47))
    ign = ids_del_tablero(G, t["diccionario"])
    assert set(range(10)) <= ign and set(ids) <= ign                 # los dos tableros, fuera de las herramientas
    assert not ({e["id"] for e in config.AUTONOMO_HERRAMIENTAS} & set(ids))
    img = board.generateImage((7 * 80 + 80, 5 * 80 + 80), marginSize=40)
    corners, cids, _, m_ids, _ = detectar_tablero(det, board, img)
    assert cids is not None and len(cids) >= 20


# ── proceso de la cámara: pose de cada imagen y solo quieta ─────────────────────────────────
def test_historial_interpola_y_sabe_si_esta_quieto():
    h = CM.HistorialPoses()
    for k in range(11):                                               # J1 de 0 a 10° en 1 s
        h.agregar(100.0 + 0.1 * k, [math.radians(k), 0, 0, 0, 0, 0])
    assert math.degrees(h.en(100.55)[0]) == pytest.approx(5.5, abs=1e-6)
    assert not h.quieto(101.0, 0.3)
    for k in range(1, 6):
        h.agregar(101.0 + 0.1 * k, [math.radians(10), 0, 0, 0, 0, 0])
    assert h.quieto(101.5, 0.3)
    assert h.en(103.0) is None                                        # sin pose de ese momento


class _Det:
    def __init__(self):
        self.T_mundo_cam, self.olvidos, self.calib_externa = "sin tocar", 0, False

    def olvidar(self):
        self.olvidos += 1


def test_mide_solo_quieta_y_olvida_al_moverse(cadena, X_modelo):
    from skill_shield.autonomo.camara import EstadoMuneca
    h = CM.HistorialPoses()
    pose = CM.PoseMuneca(cadena, X_modelo, "calibrada", quieta_s=0.3, quieta_deg_s=0.5, historial=h)
    d = _Det()
    e = EstadoMuneca(pose, [d, None])
    assert d.calib_externa and d.T_mundo_cam is None
    for k in range(8):                                                # quieto en Q0
        h.agregar(10.0 + 0.05 * k, Q0)
    assert e.actualizar(10.35) and np.allclose(d.T_mundo_cam, cadena.fk_marcos(Q0)[5] @ X_modelo)
    n = d.olvidos
    assert e.actualizar(10.35) and d.olvidos == n                     # misma parada: no olvida
    for k in range(1, 6):                                             # se mueve
        h.agregar(10.35 + 0.05 * k, Q0 + np.radians([2.0 * k, 0, 0, 0, 0, 0]))
    assert not e.actualizar(10.6) and d.T_mundo_cam is None and d.olvidos > n and "mueve" in e.motivo
    q1 = Q0 + np.radians([10.0, 0, 0, 0, 0, 0])
    for k in range(1, 9):                                             # se para en otro sitio
        h.agregar(10.6 + 0.05 * k, q1)
    assert e.actualizar(11.0) and np.allclose(d.T_mundo_cam, cadena.fk_marcos(q1)[5] @ X_modelo)


def test_los_detectores_olvidan():
    from skill_shield.autonomo.herramientas import DetectorHerramientas
    from skill_shield.autonomo.herramientas_yolo import DetectorYOLO
    from skill_shield.autonomo.pelotas import DetectorPelotas
    dh, dp = DetectorHerramientas(G, RAIZ), DetectorPelotas(G, RAIZ)
    dh.seg[20], dh.desconocidos[7], dp.pistas[1] = object(), 0.0, object()
    dh.olvidar()
    dp.olvidar()
    assert not dh.seg and not dh.desconocidos and not dp.pistas
    y = DetectorYOLO(G, RAIZ, modelo=object(), hilo=False, rol="a")
    y.pistas[5] = object()
    y.dar(np.zeros((48, 64, 3), np.uint8), np.eye(3), None, None)
    g0 = y.generacion
    y.olvidar()
    assert y.generacion == g0 + 1 and y._entrada is None and not y.pistas
    for d in (dh, dp, y):                                             # con la pose puesta desde fuera no se recarga
        d.calib_externa, d.T_mundo_cam = True, np.eye(4)
        d._recargar(time.monotonic() + 10.0)
        assert np.allclose(d.T_mundo_cam, np.eye(4))


def test_sobre_las_piezas_de_la_mano():
    caps = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.02]])           # cápsula de 2 cm de radio
    P = np.array([[0.0, 0.025, 0.05], [0.0, 0.10, 0.05]])
    assert list(CM.sobre_capsulas(P, caps, 0.01)) == [True, False]


# ── tarea ────────────────────────────────────────────────────────────────────────────────────
class _FR5:
    conectado, en_error = True, False

    def __init__(self):
        self.q = Q0.copy()

    def publicar(self, q):
        self.q = np.array(q)

    def habilitar(self, si=True):
        pass

    def estado(self):
        return dict(estado=0)


def _calibrada(tmp_path, X):
    ruta = str(tmp_path / "camara_muneca.json")
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(dict(T_brida_cam=np.asarray(X).tolist()), f)
    return ruta


def test_la_tarea_se_acerca_a_mirar_una_vez(tmp_path, X_modelo):
    from skill_shield.autonomo import tarea as TA
    cfg = dict(G, AUTONOMO_CAM_A=True, AUTONOMO_CAM_A_MONTAJE="muneca",
               AUTONOMO_CAM_A_MUNECA_ARCHIVO=_calibrada(tmp_path, X_modelo), AUTONOMO_TAREA_MOVER_MANO=False,
               AUTONOMO_TAREA_PRECALENTAR=False)
    t = TA.Tarea(cfg, RAIZ, _FR5(), simulacro=False)
    assert t.cam_a_muneca
    t._fuente_plan, t._fuente_herr = "cabeza", None
    bola = dict(id=100, tipo="pelota", diametro_m=0.067, T_mundo=np.eye(4).tolist())
    m = t._mirar_con_la_muneca(bola, True)
    assert m is not None and np.allclose(m["T_brida_cam"], X_modelo) and m["r"] == pytest.approx(0.0335)
    assert t._mirar_con_la_muneca(bola, True) is None                 # una vez por objetivo e intento
    t._fuente_plan = "a"                                              # ya medida con la A: no hace falta
    assert t._mirar_con_la_muneca(dict(bola, id=101), True) is None
    sin = TA.Tarea(dict(cfg, AUTONOMO_CAM_A_MUNECA_ARCHIVO=str(tmp_path / "no.json")), RAIZ, _FR5(), simulacro=False)
    sin._fuente_plan = "cabeza"
    assert sin._mirar_con_la_muneca(bola, True) is None               # sin calibrar, no
    sim = TA.Tarea(cfg, RAIZ, _FR5(), simulacro=True)
    sim._fuente_plan = "cabeza"
    assert sim._mirar_con_la_muneca(bola, True) is None               # en simulacro la cámara no se movería


def test_postura_para_mirar_con_la_muneca(cadena, X_modelo):
    from skill_shield.autonomo import tarea as TA
    pl = TA.Planificador(cadena, dict(G, AUTONOMO_TAREA_PLANIFICADOR="propio"))
    c = np.array([0.35, -0.45, -0.15 + 0.0335])
    plan = pl.plan_mirar_muneca(Q0, c, X_modelo, dist=0.32, radio=0.0335, dur=1.5)
    assert plan is not None and plan.replanificar and plan.mirar_muneca
    assert [f.nombre for f in plan.fases][-1] == "Mirar con la cámara de la muñeca" and plan.fases[-1].dur == 1.5
    Tc = cadena.fk_marcos(plan.q_final)[5] @ X_modelo
    v = c - Tc[:3, 3]
    assert np.linalg.norm(v) == pytest.approx(0.32, abs=0.005)
    assert math.degrees(math.acos(float(v @ Tc[:3, 2]) / np.linalg.norm(v))) < 3.0     # mirándolo
    assert pl.motivo(plan.q_final) is None


# ── zonas prohibidas J5-J6 ───────────────────────────────────────────────────────────────────
def test_las_zonas_de_config_protegen_la_brida_y_la_camara():
    sys.path.insert(1, os.path.join(RAIZ, "calibraciones"))
    from comprobar_zonas_j5j6 import comprobar
    ok, info = comprobar(G, paso_deg=10.0, verbose=False)
    assert ok, info.get("propuestas")
    assert 0.015 < info["hueco_min"] < 0.03                           # cerca, pero sin tocar, en el gemelo


# ── la calibración automática de la muñeca, entera, con el robot y la cámara simulados ─────────────
def test_calibracion_automatica_de_la_muneca_simulada(cadena, X_modelo, monkeypatch, tmp_path, capsys):
    """--camara muneca --auto de principio a fin (la Sesion de verdad, con el robot, la cámara y el pedal simulados
    como en test_calibracion_robot.py): explora, planifica con el tablero fijo, mide y acierta dónde va la cámara."""
    import types
    import test_calibracion_robot as TC
    crc = TC.crc
    reloj = TC.RelojSimulado()
    monkeypatch.setattr(crc, "time", reloj)
    g = TC._conf(CALIB_ROBOT_ARCHIVO=str(tmp_path / "sin_cabeza.json"))      # (sin la cámara de cabeza como caja)
    monkeypatch.setattr(crc, "cfg", types.SimpleNamespace(**g))
    for nombre in ("CAMARA", "CAM_MXID", "CAM_NOMBRE", "ARCHIVO", "POSTURAS", "MUESTRAS", "EN_MANO", "TABLERO",
                   "DISTANCIA", "AMPLITUD"):
        monkeypatch.setattr(crc, nombre, getattr(crc, nombre))               # (se deja todo como estaba al acabar)
    for nombre, valor in dict(N_AUTO=20, VEL_MAX=10.0, ESPERA_S=1.0, ERROR_MAX=5.0, N_VERIFICAR=4, AUTO_RESET=True,
                              SIN_AVANCE_S=5.0, RADIO_MANO=0.13).items():
        monkeypatch.setattr(crc, nombre, valor)
    crc.elegir_camara("muneca")
    assert crc.EN_MANO and crc.TABLERO["primer_id"] == 30
    for nombre in ("ARCHIVO", "POSTURAS", "MUESTRAS"):
        monkeypatch.setattr(crc, nombre, str(tmp_path / f"{nombre.lower()}.json"))
    X = _T([0.01, -0.015, 0.02], [0.002, 0.003, -0.002]) @ X_modelo         # la cámara de verdad
    q0 = np.radians(TC.Q0_DEG)
    T_cb0 = np.eye(4)
    T_cb0[:3, 3] = [-0.105, -0.075, 0.35]                                    # el tablero de frente, a 35 cm
    Y = cadena.fk_marcos(q0)[5] @ X @ T_cb0

    class SesionMuneca(TC.SesionSimulada):
        def _mirar(self, hud=()):
            self._reloj.t += TC.PASO_S
            if self._reloj.monotonic() > self._t_tope:
                raise TimeoutError("la sesión simulada lleva demasiado tiempo")
            self.fr5.avanzar(TC.PASO_S)
            T_ct = C.inv_T(self.cadena.fk_marcos(np.radians(self.fr5.q))[5] @ X) @ Y
            centro = (self.P @ T_ct[:3, :3].T + T_ct[:3, 3]).mean(0)
            de_frente = float(T_ct[:3, 2] @ centro) / float(np.linalg.norm(centro)) > math.cos(math.radians(60.0))
            self.T_ct = TC._detectar(T_ct, self._tablero, self._rng) if de_frente else None
            self.txt_tab = "simulado" if self.T_ct is not None else "no se ve"
            return True

    fr5 = TC.FR5Simulado(q0, limites=np.radians(np.column_stack([TC.SERVO_MIN_DEG, TC.SERVO_MAX_DEG])))
    s = SesionMuneca(cadena, reloj, fr5, None, crc.TABLERO, tope_s=1500.0)
    ok = crc.modo_auto(s)
    salida = capsys.readouterr().out
    assert ok is True, salida[-1500:]
    res = C.cargar_muneca(crc.ARCHIVO)
    assert res["montaje"] == "muneca" and res["n_muestras"] >= 20
    assert np.linalg.norm(res["T_brida_cam"][:3, 3] - X[:3, 3]) < 0.003
    assert C.angulo_R(res["T_brida_cam"][:3, :3].T @ X[:3, :3]) < 0.3
    assert np.linalg.norm(res["T_mundo_tablero"][:3, 3] - Y[:3, 3]) < 0.005
    assert "frente al gemelo" in salida                                       # dice cuánto se separa del gemelo
