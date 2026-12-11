"""Revisión: lo que usaba la mano «envolvente» del parche de las cápsulas donde hacía falta la mano de verdad,
coger herramientas de forma conocida (YOLO o catálogo) y la frenada del servo (esta, en test_fr5_servo.py).

· Afinar: con la calibración REAL de la cámara de cabeza, encima de la pelota el robot no se la tapa (con la
  envolvente salía tapada del todo y no se afinaba nunca).
· GRABACIÓN: contra el mapa y la base del objeto, la mano va con sus piezas en su postura (frena a unos 3,6 cm de la
  mesa y no mete los dedos en la base); sin piezas, la cápsula recta de siempre. Las herramientas del YOLO ponen la
  zona en su caja, no en el agarre.
· Herramientas: la mano cruza el mango; la herramienta cogida cuenta en las comprobaciones (mapa y brazo); el cierre
  va con los táctiles; la punta sale de cómo se ha cogido; y el plan se ejecuta entero."""
import math
import os
import sys

import numpy as np
import pytest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

import config                                                                     # noqa: E402
from skill_shield.autonomo import tarea as TA                                     # noqa: E402
from skill_shield.autonomo.choque_mano import nubes_mjcf, reducir                 # noqa: E402
from skill_shield.teleop_fr5.cinematica import cargar_cadena                      # noqa: E402
from skill_shield.teleop_fr5.colision_mapa import ColisionConMapa, zona_de        # noqa: E402
from skill_shield.teleop_fr5.ik_teleop import ModeloColision                      # noqa: E402

G = {k: getattr(config, k) for k in dir(config) if k.isupper()}
G["AUTONOMO_CAM_A_OBLIGATORIA"] = False
Q0 = np.radians([93.0, -17.0, 53.0, 43.0, 105.0, 25.0])


@pytest.fixture(scope="module")
def cadena():
    return cargar_cadena(config.RUTA_XML, verbose=False)


@pytest.fixture(scope="module")
def pl(cadena):
    return TA.Planificador(cadena, G)


def _plano(p):
    T = np.eye(4)
    T[:3, 3] = p
    return T


# ══════════════════════ 1 · afinar con la calibración real ══════════════════════
def test_al_afinar_la_mano_no_tapa_la_pelota_a_la_camara(cadena):
    from skill_shield.autonomo.calibracion import cargar
    T_cam = cargar(os.path.join(RAIZ, "calibraciones/datos/camara_robot.json"))["T_mundo_cam"]
    pl = TA.Planificador(cadena, G, T_cam)
    bola = np.array([0.35, -0.45, -0.15])
    # (dejada 15 cm al lado, no 20: ahí la mano 8 mm más lejos de la brida intermedia queda justo en el límite
    # de la holgura con la mesa, ver DEJAR en test_tarea.py)
    plan = pl.planificar_pelota(Q0, _plano(bola), 0.067, _plano(bola + [-0.15, 0.0, 0.0]))
    nombres = [f.nombre for f in plan.fases]
    i = nombres.index("Afinar con la cámara")
    q = next(f.qs[-1] for f in reversed(plan.fases[:i]) if f.qs is not None)
    f = pl.fraccion_tapada(q, plan.pelota["c"], plan.pelota["r"])
    assert f is not None and f < pl.tapada_max, f                  # con la envolvente de la mano: 1,0
    # la mano sí tapa si se pone entre la cámara y la pelota: con sus puntos, no con la envolvente
    T5 = cadena.fk_marcos(q)[5]
    P = pl._mano_pts0 @ T5[:3, :3].T + T5[:3, 3]
    c_detras = T_cam[:3, 3] + 1.6 * (P.mean(0) - T_cam[:3, 3])
    assert pl.fraccion_tapada(q, c_detras, 0.02) > 0.5


# ══════════════════════ 1 · GRABACIÓN: la mano de verdad contra el mapa ══════════════════════
def _palma_abajo(cadena, semilla=0):
    rng = np.random.default_rng(semilla)
    while True:
        q = rng.uniform(cadena.limites[:, 0], cadena.limites[:, 1])
        m = cadena.fk_marcos(q)
        if m[6][2, 0] > 0.9:                       # +X de mano_mount hacia arriba: la palma mira abajo
            return q, m


def _mesa(z, centro, lado=0.6, res=0.02):
    g = np.arange(-lado / 2, lado / 2 + 1e-9, res)
    X, Y = np.meshgrid(g, g)
    return np.column_stack([X.ravel() + centro[0], Y.ravel() + centro[1], np.full(X.size, z)])


def test_grabacion_con_las_piezas_de_la_mano(cadena):
    col = ColisionConMapa(ModeloColision(cadena), margen=0.02)
    mano = nubes_mjcf(config.RUTA_XML, 0.006)["mano"]
    piezas_w3 = reducir(mano, 0.01)                # piezas de prueba: bolitas de 6 mm sobre las mallas
    for s in range(4):
        q, m = _palma_abajo(cadena, s)
        T5 = m[5]
        Pp = piezas_w3 @ T5[:3, :3].T + T5[:3, 3]
        col.poner_mano(np.hstack([Pp, Pp, np.full((len(Pp), 1), 0.006)]), q)
        z = float((mano @ T5[:3, :3].T + T5[:3, 3])[:, 2].min())          # lo más bajo de la mano
        c = Pp.mean(0)
        # mesa del mapa: el centro de los cubos a 5 cm por debajo → libre; a 2 cm → frena
        col.poner_mapa(_mesa(z - 0.05, c), 0.02)
        assert not [x for x in col.colisiones(q) if x[1] == "mapa" and x[0] == "mano"]
        col.poner_mapa(_mesa(z - 0.02, c), 0.02)
        assert ("mano", "mapa") in [x[:2] for x in col.colisiones(q)]
        # base del objeto (zona): la mano 1 cm encima (las piezas de prueba sobresalen 6 mm), libre; con los dedos
        # 1,5 cm dentro, choca
        zona = (c[:2].copy(), 0.30, z - 0.01, z + 0.3, z - 0.1)
        col.poner_mapa(np.zeros((0, 3)), 0.02, [zona])
        assert not [x for x in col.colisiones(q) if x[1] == "mesa" and x[0] == "mano"]
        zona = (c[:2].copy(), 0.30, z + 0.015, z + 0.3, z - 0.1)
        col.poner_mapa(np.zeros((0, 3)), 0.02, [zona])
        assert ("mano", "mesa") in [x[:2] for x in col.colisiones(q)]
    # sin piezas: la cápsula recta de siempre (una, de la brida a la punta de los dedos, dedos finos en la zona)
    col.poner_mano(None, q)
    mano_caps = [k for k in col._capsulas_mapa(q, m) if k[4] == "mano"]
    assert len(mano_caps) == 1 and mano_caps[0][2] == pytest.approx(ModeloColision.R_MANO)
    assert mano_caps[0][3] == pytest.approx(col.radio_dedos) and np.allclose(mano_caps[0][0], m[5][:3, 3])


def test_zona_de_una_herramienta_del_yolo_en_su_caja():
    T_agarre, T_caja = _plano([0.3, -0.4, -0.10]), _plano([0.34, -0.4, -0.115])      # agarre: arriba del mango
    det = dict(tipo="herramienta", fuente="yolo", T_mundo=T_agarre, T_caja_mundo=T_caja, caja=[0.10, 0.02, 0.015])
    cxy, _rh, z_base, _z_arriba, _z_abajo = zona_de(det)
    assert z_base == pytest.approx(-0.13)                                             # la mesa, no 1,5 cm más arriba
    assert np.allclose(cxy, [0.34, -0.4])


def test_quitar_el_robot_del_mapa_sin_la_postura_de_la_mano(cadena):
    from skill_shield.autonomo.mapa import capsulas_robot
    mod = ModeloColision(cadena)
    caps = capsulas_robot(mod, Q0, con_mano=True)
    assert sum(1 for _, _, r in caps if r > 0.10) <= 1                 # la envolvente de la mano (13 cm) ya no
    m = cadena.fk_marcos(Q0)
    assert any(np.allclose(a, m[5][:3, 3]) and r == pytest.approx(ModeloColision.R_MANO) for a, b, r in caps)


# ══════════════════════ 2 · herramientas de forma conocida ══════════════════════
def _sitios(cadena, pl, semilla=4):
    """Una herramienta tumbada (como la publica el YOLO: agarre arriba del mango, x hacia la cabeza, z arriba) y
    los marcadores de uso y de dejada donde el robot llega (los de test_tarea)."""
    sys.path.insert(0, os.path.join(RAIZ, "tests"))
    import test_tarea as TT
    _, m_u, m_d = TT._escenario(cadena, pl)
    rng = np.random.default_rng(semilla)
    while True:
        q = Q0 + rng.normal(0, 0.3, 6)
        if pl.motivo(q) is None:
            break
    p = pl._palma(q) - np.array([0.0, 0.0, pl.d_previa + 0.02])
    yaw = rng.uniform(0, 2 * math.pi)
    x, z = np.array([math.cos(yaw), math.sin(yaw), 0.0]), np.array([0.0, 0.0, 1.0])
    T_h = np.eye(4)
    T_h[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T_h[:3, 3] = p
    T_c = T_h.copy()
    T_c[:3, 3] = p + 0.04 * x - 0.015 * z
    return T_h, m_u, m_d, dict(caja=[0.10, 0.02, 0.015], T_caja=T_c, punta=True)


@pytest.fixture(scope="module")
def plan_herr(cadena, pl):
    for s in (4, 5, 6, 7):
        T_h, m_u, m_d, geo = _sitios(cadena, pl, s)
        try:
            return pl.planificar(Q0, T_h, m_u, m_d, geo=geo), T_h, geo
        except TA.ErrorPlan:
            continue
    pytest.fail("ninguna herramienta de prueba tiene plan")


def test_la_mano_cruza_el_mango(cadena, pl, plan_herr):
    plan, T_h, geo = plan_herr
    i = [f.nombre for f in plan.fases].index("Acercar la mano")
    R = cadena.fk_marcos(plan.fases[i].qs[-1])[6][:3, :3]
    ang = math.degrees(math.acos(min(1.0, abs(float(R[:, 1] @ geo["T_caja"][:3, 0])))))
    assert ang >= 90.0 - math.degrees(pl.herr_giro_max) - 0.5, ang          # dedos ⟂ mango (±20°)
    assert plan.herramienta["cruzando"] and plan.herramienta["alargada"]
    # los giros que se prueban: todos con los dedos cruzando el eje
    ang_ok = pl._angulos_cruzando(geo["T_caja"][:3, 0])
    a = np.array([0.0, 0.0, 1.0])
    for ang_ in ang_ok(a):
        f = pl.T_palma(T_h, ang_, pl.d_previa, a)[:3, 1]
        assert abs(float(f @ geo["T_caja"][:3, 0])) <= math.sin(pl.herr_giro_max) + 1e-9


def test_la_herramienta_cogida_cuenta(cadena, pl, plan_herr):
    plan, _T_h, _geo = plan_herr
    nombres = [f.nombre for f in plan.fases]
    i_cerrar = nombres.index("Cerrar la mano (coger)")
    i_soltar = nombres.index("Abrir la mano (dejar)")
    for k, f in enumerate(plan.fases):
        if f.qs is None:
            continue
        lleva = f.mano_chk[1] is not None
        assert lleva == (i_cerrar < k < i_soltar), f.nombre              # de cerrar a soltar, la lleva
    f = plan.fases[nombres.index("Ir al punto de dejada")]
    q = f.qs[len(f.qs) // 2]
    with pl.con_mano(*f.mano_chk):
        assert pl.choque.carga is not None                               # también contra el brazo y el soporte
        T5 = cadena.fk_marcos(q)[5]
        P = pl._carga @ T5[:3, :3].T + T5[:3, 3]
        H = pl._mano_pts @ T5[:3, :3].T + T5[:3, 3]
        lejos = P[np.linalg.norm(P[:, None] - H[None], axis=2).min(axis=1) > 0.10]
        assert len(lejos)                                                # la herramienta sobresale de la mano
        obst = lejos[np.argmax(np.linalg.norm(lejos - H.mean(0), axis=1))]
    pl.poner_mapa(obst[None, :], 0.02)
    try:
        with pl.con_mano(*f.mano_chk):
            m = pl.motivo(q)
        assert m is not None and m.startswith("la herramienta que lleva"), m
        with pl.con_mano(None, None):
            assert pl.motivo(q) is None                                   # con la mano sola, nada
    finally:
        pl.poner_mapa(None, 0.02)
    assert pl.choque.carga is None                                       # al salir del contexto se quita


def test_choque_mano_con_carga_contra_el_brazo(cadena, pl):
    q = Q0
    m = cadena.fk_marcos(q)
    ch = pl.choque
    assert ch.ok(q)
    _, arbol = ch.arboles["forearm_Link"]
    T2, T5 = m[2], m[5]
    p = (T2[:3, :3] @ arbol.data[len(arbol.data) // 2] + T2[:3, 3])       # en la superficie del antebrazo
    ch.poner_carga(((p - T5[:3, 3]) @ T5[:3, :3])[None, :], 0.02)
    try:
        assert not ch.ok(q) and "la herramienta que lleva" in ch.motivo(q)
    finally:
        ch.poner_carga(None)
    assert ch.ok(q)


def test_punta_de_la_herramienta_cogida(cadena, pl, plan_herr):
    plan, _T_h, geo = plan_herr
    i = [f.nombre for f in plan.fases].index("Acercar la mano")
    Tm = cadena.fk_marcos(plan.fases[i].qs[-1])[6]
    punta = Tm[:3, :3] @ plan.herramienta["punta"] + Tm[:3, 3]
    Tc = geo["T_caja"]
    assert np.allclose(punta, Tc[:3, :3] @ [0.10, 0.0, 0.0] + Tc[:3, 3], atol=1e-6)
    assert np.allclose(Tm[:3, :3] @ plan.herramienta["eje"], Tc[:3, 0], atol=1e-6)


def test_cierre_con_tactiles_y_plan_entero(cadena, pl, plan_herr):
    plan, _, _ = plan_herr
    f = next(f for f in plan.fases if f.nombre == "Cerrar la mano (coger)")
    assert f.cierre_tactil["destino"] == "agarre" and f.cierre_tactil["apretar"] == "herr_apretar"
    posturas = dict(abierta=TA.MANO_ABIERTA, agarre=TA.MANO_AGARRE)
    # sin táctiles: hasta la postura del modelo, y el plan se recorre entero
    ej = TA.Ejecutor(plan, posturas, math.radians(15), math.radians(30), fk_palma=pl._palma)
    for _ in range(200000):
        if ej.terminado:
            break
        ej.avanzar(0.05)
    assert ej.terminado and np.allclose(ej.q(), plan.fases[-1].qs[-1])
    # con táctiles: el índice toca a mitad de cierre → se para ahí y luego aprieta un poco (no hasta el puño)
    toque = {"t": 0}

    def contactos():
        toque["t"] += 1
        return {"Índice": 0.0 if toque["t"] < 8 else 1.0, "Pulgar": 0.0, "Corazón": 0.0, "Anular": 0.0,
                "Meñique": 0.0}
    ej = TA.Ejecutor(plan, posturas, math.radians(15), math.radians(30), contactos=contactos)
    i_cerrar = [x.nombre for x in plan.fases].index("Cerrar la mano (coger)")
    while ej.i <= i_cerrar + 1:                          # cierra y «sujetarla»
        ej.avanzar(0.05)
    k = 11                                               # una articulación del índice (DEDOS_CTRL)
    assert "Índice" in ej.cierre_info["tocados"]
    assert 0.0 < ej.mano()[k] < TA.MANO_AGARRE[k] - 0.05
