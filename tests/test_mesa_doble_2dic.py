"""
«La escena fija tapa los objetos»: la MESA DOBLE de dos cámaras que no coinciden en altura.

La cámara de cabeza y la A veían la mesa a 3,3 cm de altura distinta. Cada una pone su mesa (planos del mapa y, al
escanear, cajas de la escena fija) y salen dos tapas, una encima de otra. La pelota se apoya en la de la cámara que la
midió y la otra la atravesaba: «bajar a la pelota: la mano tocaría la mesa», con escena fija y sin ella (lo de 23-nov
solo bajaba la tapa en la que se apoya la pelota). Ahora, en ese plan, la tapa que la atraviesa baja a la pelota.

Y el escaneo automático de la escena fija se quedaba con lo que hubiera en la mesa además del objetivo y los
marcadores (una herramienta al lado de la pelota): ahora quita todo lo que ven las dos cámaras.

    python -m pytest tests/test_mesa_doble_2dic.py -q
"""
import copy
import json
import os
import sys

import numpy as np
import pytest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "tests"))
sys.path.insert(0, os.path.join(RAIZ, "herramientas_diagnostico"))

import config                                                        # noqa: E402
from skill_shield.autonomo import tarea as TA                        # noqa: E402

G = {k: getattr(config, k) for k in dir(config) if k.isupper()}
G["AUTONOMO_TAREA_PLANIFICADOR"] = "propio"
DATOS = os.path.join(RAIZ, "tests", "datos")
Q0 = np.radians([93.0, -17.0, 53.0, 43.0, 105.0, 25.0])


@pytest.fixture(scope="module")
def cadena():
    from skill_shield.teleop_fr5.cinematica import cargar_cadena
    return cargar_cadena(G["RUTA_XML"], verbose=False)


# ══════════════════════ con escena fija: el caso real del 23-nov con la mesa doble ══════════════════════
def _caso_23nov():
    d = dict(np.load(os.path.join(DATOS, "caso_pelota_camara_a_23nov.npz"), allow_pickle=False))
    return d, json.loads(str(d["info"]))


def _escena_doble(tmp_path, z_bajo, dz):
    """La escena fija del 23-nov con la caja de la pelota (mesa_3) DOS veces: la de la A, con la tapa donde se apoya la
    pelota, y la de la cabeza dz más alta. Un poco más grandes que las escaneadas, para que la pelota quede dentro de
    las dos (si no, la de 23-nov ya la bajaba)."""
    with open(os.path.join(DATOS, "escena_fija_23nov.json"), encoding="utf-8") as f:
        e = json.load(f)
    m3 = next(b for b in e["cajas"] if b["nombre"] == "mesa_3")
    m3["semi"][0] += 0.05
    m3["semi"][1] += 0.05
    fondo = m3["centro"][2] - m3["semi"][2]
    a = copy.deepcopy(m3)
    a["nombre"] = "mesa_3_camara_a"
    a["centro"][2], a["semi"][2] = 0.5 * (z_bajo + fondo), 0.5 * (z_bajo - fondo)
    m3["centro"][2], m3["semi"][2] = 0.5 * (z_bajo + dz + fondo), 0.5 * (z_bajo + dz - fondo)
    e["cajas"].append(a)
    ruta = tmp_path / "escena_doble.json"
    ruta.write_text(json.dumps(e))
    return str(ruta)


def _planificador_fijo(cadena, ruta_escena, **cambios):
    from skill_shield.autonomo.calibracion import cargar
    T_cab = cargar(os.path.join(RAIZ, "calibraciones", "datos", "camara_robot.json"))["T_mundo_cam"]
    os.environ["SKILL_SHIELD_ESCENA_FIJA"] = "1"
    try:
        return TA.Planificador(cadena, dict(G, AUTONOMO_ESCENA_FIJA_ARCHIVO=ruta_escena, **cambios), T_cab)
    finally:
        os.environ["SKILL_SHIELD_ESCENA_FIJA"] = "0"


@pytest.mark.parametrize("dz", [0.020, 0.033])
def test_mesa_doble_en_la_escena_fija(cadena, tmp_path, dz):
    from banco_planes import planificar
    d, info = _caso_23nov()
    c = d["T"][0][:3, 3]
    z_bajo = float(c[2]) - info["diametro"] / 2
    ruta = _escena_doble(tmp_path, z_bajo, dz)
    pl = _planificador_fijo(cadena, ruta, AUTONOMO_TAREA_MESA_NO_ATRAVIESA=False)
    with pytest.raises(TA.ErrorPlan, match="la mano tocaría la mesa"):          # lo de antes
        planificar(pl, d, info)
    pl = _planificador_fijo(cadena, ruta)
    plan = planificar(pl, d, info)
    assert abs(plan.pelota["c"][2] - c[2]) < 0.005                             # a la altura de la cámara A
    assert any("altura distinta" in a for a in pl.avisos)                       # y se dice en la web


# ══════════════════════ sin escena fija: los planos y los cubos de las dos cámaras ══════════════════════
R, RES = 0.0325, 0.02
ZT = -0.25


def _escena_viva(dz):
    import test_mapa_tsdf as TM
    T = TM._T()
    c = np.array([0.35, -0.45, ZT + R])
    g_ = np.arange(-0.3, 0.3001, RES)
    X, Y = np.meshgrid(g_, g_)
    xy = np.column_stack([X.ravel() + c[0], Y.ravel() + c[1]])

    def capa(z):
        return (np.floor(np.column_stack([xy, np.full(len(xy), z)]) / RES) + 0.5) * RES
    poli = [[c[0] - 0.3, c[1] - 0.3], [c[0] + 0.3, c[1] - 0.3], [c[0] + 0.3, c[1] + 0.3], [c[0] - 0.3, c[1] + 0.3]]
    mapa = [capa(ZT - 0.5 * RES)]
    sup = [(ZT, poli)]
    if dz:                                     # la otra cámara: su mesa dz más alta, de dos cubos de grueso (TSDF)
        mapa += [capa(ZT + dz - 0.5 * RES), capa(ZT + dz + 0.5 * RES)]
        sup.append((ZT + dz, poli))
    return T, c, np.vstack(mapa), sup, poli


def _plan_vivo(cadena, dz, **cambios):
    from skill_shield.autonomo.tarea import zona_excluida
    T, c, mapa, sup, poli = _escena_viva(dz)
    dej = np.array([0.20, -0.62, ZT + 0.002])
    pl = TA.Planificador(cadena, dict(G, **cambios), T_mundo_cam=T)
    h = dict(tipo="pelota", T_mundo=np.r_[np.c_[np.eye(3), c], [[0, 0, 0, 1]]], diametro_m=2 * R)
    pl.poner_mapa(mapa, RES, zona_excluida(h, T, G) + [(dej, 0.09)])
    pl.poner_visto(dict(res=RES, origen=None, n=None, conocido=None, superficies=sup))
    Tp, Td = np.eye(4), np.eye(4)
    Tp[:3, 3], Td[:3, 3] = c, dej
    return pl, pl.planificar_pelota(Q0, Tp, 2 * R, Td, apoyo_z=ZT, apoyo_poligono=poli)


def test_mesa_doble_sin_escena_fija(cadena):
    with pytest.raises(TA.ErrorPlan, match="la mano tocaría la mesa"):          # lo de antes
        _plan_vivo(cadena, 0.033, AUTONOMO_TAREA_MESA_NO_ATRAVIESA=False)
    pl, plan = _plan_vivo(cadena, 0.033)
    assert "Bajar a la pelota" in [f.nombre for f in plan.fases]
    assert any("3.3 cm de altura distinta" in a for a in pl.avisos)
    # los cubos de la mesa de la otra cámara ya no estorban (su capa se quita a la altura a la que se ve)
    assert not len(pl._arbol.data[pl._arbol.data[:, 2] > ZT + 0.01]) if pl._arbol is not None else True


def test_una_sola_mesa_como_antes(cadena):
    pl, _plan = _plan_vivo(cadena, None)
    assert not pl._tapas_bajadas or all(zn is None for *_, zn in pl._tapas_bajadas)
    assert not any("altura distinta" in a for a in pl.avisos)


def test_que_tapas_se_bajan(cadena):
    """Solo las que atraviesan la pelota (entre su parte de abajo y la de arriba, con la pelota encima) y menos de
    AUTONOMO_TAREA_MESA_ATRAVIESA_MAX_M."""
    pl = TA.Planificador(cadena, G)
    c, r = np.array([0.35, -0.45, ZT + R]), R

    def cuadro(x, y, s=0.2):
        return [[x - s, y - s], [x + s, y - s], [x + s, y + s], [x - s, y + s]]
    pl._superficies = [(ZT, cuadro(*c[:2])),                          # en la que se apoya: no
                       (ZT + 0.033, cuadro(*c[:2])),                  # la misma mesa más alta: sí
                       (ZT + 0.06, cuadro(*c[:2])),                   # 6 cm: algo mal medido, no se toca
                       (ZT + 0.02, cuadro(c[0] + 0.3, c[1], 0.05)),   # una caja al lado (a 25 cm): no
                       (ZT + 0.09, cuadro(*c[:2]))]                   # por encima de la pelota: no
    pl._tapas_bajadas = [(c[:2].copy(), r + 0.01, ZT, None)]
    assert pl._tapas_que_atraviesan(c, r) == [(pytest.approx(ZT + 0.033), pytest.approx(ZT))]
    pl._tapas_bajadas = []
    pl.mesa_no_atraviesa = False
    assert pl._tapas_que_atraviesan(c, r) == []


def test_las_tapas_bajadas_no_pasan_al_plan_siguiente(cadena):
    """Eran de UN plan de la pelota: antes se quedaban para el siguiente (también para uno de herramienta)."""
    pl, _ = _plan_vivo(cadena, 0.033)
    assert pl._tapas_bajadas
    pl.poner_mapa(None, RES)
    assert pl._tapas_bajadas == [] and pl._avisos_apoyo == []


# ══════════════════════ escaneo automático: fuera todo lo que se ve ══════════════════════
def _tarea_que_escanea(**cambios):
    from test_revision_23nov import EscenaFalsa
    from test_tarea import FR5Falso, PlanFalso
    fr5, escena = FR5Falso(), EscenaFalsa()

    class PlanPelota(PlanFalso):
        def __init__(self):
            self.escena, self.avisos = escena, []

        def poner_mapa(self, centros, res, excluir=()):
            return 0

        def planificar_pelota(self, q0, T, d, Td, **kw):
            raise TA.ErrorPlan("bajar a la pelota: la mano tocaría la mesa (holgura 2 cm)")
    g = dict(G, AUTONOMO_CAM_A_OBLIGATORIA=False, AUTONOMO_TAREA_MOVER_MANO=False,
             AUTONOMO_TAREA_GUARDAR_PLANES=False, AUTONOMO_TAREA_GUARDAR_FALLOS=False, **cambios)
    return TA.Tarea(g, ".", fr5, simulacro=False, fabrica_planificador=PlanPelota), fr5


def _T(p):
    T = np.eye(4)
    T[:3, 3] = p
    return T.tolist()


TALADRO_CAJA = (0.40, -0.50, 0.03)                 # centro de su caja (el agarre, en el mango, va a 8 cm)


def _ctx(fr5):
    pelota = dict(id=100, nombre="Pelota roja", tipo="pelota", estable=True, diametro_m=0.065,
                  T_mundo=_T((0.30, -0.50, 0.0)))
    dejada = dict(id=22, nombre="Punto de dejada", tipo="punto_dejada", estable=True, T_mundo=_T((0.0, -0.6, 0.1)))
    taladro = dict(id=501, nombre="taladro", tipo="herramienta", fuente="yolo", clase="taladro", estable=True,
                   T_mundo=_T((0.32, -0.50, 0.06)), T_caja_mundo=_T(TALADRO_CAJA), caja=[0.11, 0.04, 0.03])
    taladro_a = dict(taladro, id=901, T_mundo=_T((0.32, -0.51, 0.03)), T_caja_mundo=_T((0.40, -0.51, 0.0)))
    return lambda: dict(q_real=fr5.q, herramientas=[pelota, dejada, taladro], objetivo_id=100, mapa=None,
                        herramientas_a=[taladro_a])


def _esperar(t, fr5, ctx, n=500):
    import time
    for _ in range(n):
        if t.estado != "planificando":
            return
        time.sleep(0.005)
        t.paso(1 / 60, fr5.q, False, ctx)


def _tapa(excl, p, radio):
    return any(np.linalg.norm(np.array(e[:3]) - p) < 1e-6 and e[3] >= radio - 1e-6 for e in excl)


def test_el_escaneo_automatico_quita_todo_lo_que_se_ve():
    t, fr5 = _tarea_que_escanea()
    ctx = _ctx(fr5)
    t.orden({"tarea": dict(accion="planificar", id="d1")}, ctx)
    _esperar(t, fr5, ctx)
    assert t.estado == "escaneando", t.texto
    excl = t.peticion_escaneo["excluir"]
    r_caja = float(np.linalg.norm([0.11, 0.04, 0.03])) + 0.03
    assert _tapa(excl, TALADRO_CAJA, r_caja)                       # el taladro entero (su caja), no solo el agarre
    assert _tapa(excl, (0.40, -0.51, 0.0), r_caja)                 # y donde lo ve la cámara A
    assert any(np.linalg.norm(np.array(e[:3]) - (0.30, -0.50, 0.0)) < 0.06 for e in excl)   # el objetivo, como antes
    assert len(json.dumps(t.peticion_escaneo)) < 16 << 10          # cabe en el canal de «congelar»


def test_el_escaneo_automatico_como_antes_si_se_quiere():
    t, fr5 = _tarea_que_escanea(AUTONOMO_ESCENA_FIJA_AUTO_EXCLUIR_TODO=False)
    ctx = _ctx(fr5)
    t.orden({"tarea": dict(accion="planificar", id="d2")}, ctx)
    _esperar(t, fr5, ctx)
    assert t.estado == "escaneando", t.texto
    assert not _tapa(t.peticion_escaneo["excluir"], TALADRO_CAJA, 0.1)
