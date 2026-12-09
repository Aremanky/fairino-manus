"""Agarre de verdad de las herramientas: fases del plan (medir la carga, comprobar que la tiene, soltarla), palma a
radio + cara + holgura del eje del mango, «probar agarre», cortar el acercamiento al tocar, comprobación con táctiles /
carga del FR5 / cámara, carga escrita en la controladora y seguridad de los servos."""
import copy
import math
import os
import sys

import numpy as np
import pytest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "tests"))

import config  # noqa: E402
import skill_shield.autonomo.tarea as TA  # noqa: E402
from skill_shield.teleop_fr5.cinematica import cargar_cadena  # noqa: E402
from test_revision_1dic import G, Q0, _sitios  # noqa: E402
from test_tarea import FR5Falso  # noqa: E402


@pytest.fixture(scope="module")
def cadena():
    return cargar_cadena(config.RUTA_XML, verbose=False)


@pytest.fixture(scope="module")
def pl(cadena):
    return TA.Planificador(cadena, G)

POSTURAS = dict(abierta=TA.MANO_ABIERTA, agarre=TA.MANO_AGARRE)


def _plan(pl, cadena, radio=None, solo=False):
    for s in (4, 5, 6, 7):
        T_h, m_u, m_d, geo = _sitios(cadena, pl, s)
        if radio is not None:
            geo = dict(geo, radio=radio, clase="martillo", agarre={"holgura_m": 0.015})
        try:
            if solo:
                return pl.planificar_solo_coger(Q0, T_h, geo), T_h
            return pl.planificar(Q0, T_h, m_u, m_d, geo=geo), T_h
        except TA.ErrorPlan:
            continue
    pytest.fail("ninguna herramienta de prueba tiene plan")


def _recorrer(plan, pl):
    ej = TA.Ejecutor(plan, POSTURAS, math.radians(15), math.radians(30), fk_palma=pl._palma)
    for _ in range(200000):
        if ej.terminado:
            break
        ej.avanzar(0.05)
    return ej


def test_fases_y_palma_a_radio_mas_cara_mas_holgura(cadena, pl):
    plan, T_h = _plan(pl, cadena, radio=0.012)
    n = [f.nombre for f in plan.fases]
    assert n.index("Medir la carga sin la herramienta") < n.index("Acercar la mano") < n.index("Cerrar la mano (coger)")
    assert n.index("Cerrar la mano (coger)") < n.index("Comprobar que la tengo") < n.index("Ir al punto de uso")
    assert n.index("Abrir la mano (dejar)") < n.index("Carga sin la herramienta")
    assert plan.fases[n.index("Comprobar que la tengo")].comprobar == "agarre_herr"
    assert plan.fases[0].mano == "preagarre" and "preagarre" in plan.posturas
    d = plan.herramienta["d_palma"]
    assert d == pytest.approx(0.012 + pl.palma_cara + 0.015)
    f_ac = plan.fases[plan.agarre["i_bajar"]]
    assert getattr(f_ac, "parar_al_tocar", False)
    assert np.linalg.norm(pl._palma(f_ac.qs[-1]) - T_h[:3, 3]) == pytest.approx(d, abs=0.004)
    assert np.allclose(plan.fases[plan.agarre["i_subir"]].qs, f_ac.qs[::-1])     # se retira por donde llegó
    assert plan.herramienta["cdm_w3"] is not None and plan.herramienta["clase"] == "martillo"
    ej = _recorrer(plan, pl)
    assert ej.terminado and np.allclose(ej.q(), plan.fases[-1].qs[-1])


def test_probar_agarre_sin_marcadores(cadena, pl):
    plan, _ = _plan(pl, cadena, solo=True)
    n = [f.nombre for f in plan.fases]
    assert plan.nombre == "probar el agarre" and "Ir al punto de uso" not in n and "Ir al punto de dejada" not in n
    a = plan.agarre
    assert np.allclose(plan.fases[a["i_dejarla"]].qs, plan.fases[a["i_bajar"]].qs)   # la deja donde la cogió
    assert n.index("Comprobar que la tengo") < a["i_dejarla"] < a["i_soltar"]
    ej = _recorrer(plan, pl)
    assert ej.terminado and np.allclose(ej.q(), plan.fases[-1].qs[-1])


def test_cortar_el_acercamiento_al_tocar(cadena, pl):
    plan, _ = _plan(pl, cadena)
    plan = copy.deepcopy(plan)
    ej = TA.Ejecutor(plan, POSTURAS, math.radians(15), math.radians(30), fk_palma=pl._palma)
    i_b = plan.agarre["i_bajar"]
    while ej.i < i_b:
        ej.avanzar(0.05)
    for _ in range(4):
        ej.avanzar(0.05)
    q_toque = ej.q()
    hechas = ej.cortar_aqui()
    assert np.allclose(hechas[-1], q_toque)
    ej.cambiar_tramo(plan.agarre["i_subir"], hechas[::-1])
    ej.avanzar(0.01)
    assert ej.i == i_b + 1 and np.allclose(ej.q(), q_toque)                      # cierra donde ha tocado
    assert np.allclose(plan.fases[plan.agarre["i_subir"]].qs[0], q_toque)        # y se retira desde ahí


# ── la Tarea: ¿la tiene?, carga del FR5 y servos ──
class FR5Carga(FR5Falso):
    def __init__(self):
        super().__init__()
        self.carga, self.pedidas = (1.30, (0.0, 0.0, 0.0)), []

    def carga_ctrl(self):
        return self.carga

    def poner_carga(self, kg, cdm):
        self.pedidas.append((round(kg, 3), tuple(round(v, 1) for v in cdm)))
        self.carga = (kg, tuple(cdm))
        return len(self.pedidas)

    def carga_hecha(self, n):
        return 0 if n <= len(self.pedidas) else None


class EstFalso:
    def __init__(self, kg):
        self.kg, self.reinicios = kg, 0

    def mediana(self, ventana_s=0.5, ahora=None, min_n=3):
        return self.kg

    def medida(self, cdm_previo_mm=None):
        return dict(kg=self.kg, cdm_brida_mm=[0.0, 5.0, 120.0], completo=True, n=2)

    def reiniciar(self):
        self.reinicios += 1


class _PlanH:
    herramienta = dict(clase="martillo", cdm_w3=np.array([0.0, 0.0, 0.25]), agarre_mundo=None)


def _tarea(tmp_path, monkeypatch, fz, kg):
    monkeypatch.setenv("SKILL_SHIELD_REGISTRO_INTENTOS", "0")
    dedos = [dict(dedo=d, fz=v) for d, v in zip(("Pulgar", "Índice", "Corazón", "Anular", "Meñique"), fz)]
    t = TA.Tarea(dict(G, AUTONOMO_TAREA_PESOS_HERRAMIENTAS=str(tmp_path / "pesos.json")), str(tmp_path), FR5Carga(),
                 simulacro=False, tactil=lambda: dict(estado="ok", dedos=dedos), carga=EstFalso(kg))
    t.plan = _PlanH()
    t._carga_base_kg, t._carga_sin_herr = 1.30, (1.30, (0.0, 0.0, 100.0))
    return t


def test_la_tiene_tactiles_y_carga(tmp_path, monkeypatch):
    t = _tarea(tmp_path, monkeypatch, (0.6, 0.5, 0.4, 0.0, 0.0), kg=1.75)
    assert t._comprobar("agarre_herr") is None and t._agarre_notado
    (kg, cdm), = t.fr5.pedidas                       # mano + herramienta, lo que mide el FR5
    assert kg == pytest.approx(1.75) and cdm[2] > 100.0
    from skill_shield.autonomo.catalogo_agarre import leer_pesos
    assert leer_pesos(str(tmp_path / "pesos.json"))["martillo"]["kg"] == pytest.approx(0.45)
    t._comprobar("carga_soltada")                    # al soltarla, otra vez la mano sola
    assert t.fr5.pedidas[-1] == (1.30, (0.0, 0.0, 100.0)) and not t._agarre_notado


def test_no_la_tiene(tmp_path, monkeypatch):
    t = _tarea(tmp_path, monkeypatch, (0.0, 0.0, 0.0, 0.0, 0.0), kg=1.32)
    fallo = t._comprobar("agarre_herr")
    assert fallo and fallo.startswith("No la tengo") and "táctiles: no" in fallo and not t.fr5.pedidas


def test_un_dedo_y_la_carga_sube_la_tiene(tmp_path, monkeypatch):
    t = _tarea(tmp_path, monkeypatch, (0.6, 0.0, 0.0, 0.0, 0.0), kg=1.55)
    assert t._comprobar("agarre_herr") is None


def test_carga_al_empezar_la_que_mide_el_fr5(tmp_path, monkeypatch):
    t = _tarea(tmp_path, monkeypatch, (0.0,) * 5, kg=1.42)
    t._carga_al_empezar = True
    assert t._carga_antes_de_mover() is None
    assert t.fr5.pedidas == [(1.42, (0.0, 5.0, 120.0))]
    t._carga_al_empezar = True                        # ya la tiene: no se reescribe
    assert t._carga_antes_de_mover() is None and len(t.fr5.pedidas) == 1


def test_carga_fuera_de_rango_no_se_escribe(tmp_path, monkeypatch):
    t = _tarea(tmp_path, monkeypatch, (0.0,) * 5, kg=9.0)
    t._carga_al_empezar = True
    assert t._carga_antes_de_mover() is None and not t.fr5.pedidas


def test_servos_calientes(tmp_path, monkeypatch):
    t = _tarea(tmp_path, monkeypatch, (0.0,) * 5, kg=1.3)

    class Mano:
        lista = True

        def salud(self):
            return dict(temp_max=61.0, errores_hw=[])
    t.mano_activa = Mano()
    m = t._vigilar_servos()
    assert m and "61 °C" in m
    t._t_servos = -10.0
    Mano.salud = lambda self: dict(temp_max=45.0, errores_hw=[7])
    assert "7" in t._vigilar_servos()


def test_dejarla_donde_la_cogio(cadena, pl, tmp_path, monkeypatch):
    plan, _ = _plan(pl, cadena)
    plan = copy.deepcopy(plan)
    monkeypatch.setenv("SKILL_SHIELD_REGISTRO_INTENTOS", "0")
    t = TA.Tarea(dict(G), str(tmp_path), FR5Falso(), simulacro=True)
    t.plan = plan
    t.ejec = TA.Ejecutor(plan, POSTURAS, math.radians(15), math.radians(30), fk_palma=pl._palma)
    i_uso = [f.nombre for f in plan.fases].index("Ir al punto de uso")
    while t.ejec.i <= i_uso:
        t.ejec.avanzar(0.05)
        if t.ejec.i == i_uso and t.ejec.t > 0.5:
            break
    t._dejar_donde_estaba("un servo de la mano está a 61 °C")
    nuevo = t.plan
    assert nuevo.nombre == "dejarla donde estaba" and [f.nombre for f in nuevo.fases][1] == "Soltarla"
    vuelta = nuevo.fases[0].qs
    assert np.allclose(vuelta[-1], plan.fases[plan.agarre["i_bajar"]].qs[-1])  # vuelve a donde la cogió


def test_de_pie_se_coge_de_lado_y_se_levanta_en_vertical(cadena, pl):
    """Mango vertical: la mano llega en horizontal (palma de lado) y la levanta en vertical."""
    for s in range(4, 14):
        T_h, _mu, _md, geo = _sitios(cadena, pl, s)
        T_c = T_h.copy()
        T_c[:3, 3] = T_h[:3, 3] - np.array([0.0, 0.0, 0.06])      # de pie, cogida 18 cm por encima de su base
        geo = dict(caja=[0.02, 0.02, 0.12], T_caja=T_c, punta=True, de_pie=True, eje_mango=[0.0, 0.0, 1.0],
                   radio=0.012, clase="destornillador", agarre={})
        try:
            plan = pl.planificar_solo_coger(Q0, T_h, geo)
            break
        except TA.ErrorPlan:
            continue
    else:
        pytest.fail("ninguna herramienta de pie de prueba tiene plan")
    a = plan.agarre
    f_ac = plan.fases[a["i_bajar"]]
    paso = pl._palma(f_ac.qs[-1]) - pl._palma(f_ac.qs[0])                       # dirección de llegada
    assert abs(paso[2]) / np.linalg.norm(paso) <= math.sin(math.radians(pl.herr_de_lado_inc)) + 0.02
    lev = plan.fases[a["i_subir"]]
    assert lev.nombre == "Levantarla" and not a["subir_es_vuelta"] and not getattr(f_ac, "parar_al_tocar", False)
    d = pl._palma(lev.qs[-1]) - pl._palma(lev.qs[0])
    assert d[2] == pytest.approx(pl.herr_levantar, abs=0.01) and np.linalg.norm(d[:2]) < 0.01


def test_medir_herramienta_resumen():
    """herramientas_diagnostico/medir_herramienta.py: media, temblor y error del agarre y del radio."""
    sys.path.insert(0, os.path.join(RAIZ, "herramientas_diagnostico"))
    from medir_herramienta import resumen

    def h(x):
        T = np.eye(4)
        T[:3, 3] = [x, 0.2, 0.015]
        return dict(T_mundo=T.tolist(), radio_mango_m=0.013, eje_mango=[1.0, 0.0, 0.0], de_pie=False, con_mango=True,
                    clase="martillo")
    r = resumen([h(0.500), h(0.502), h(0.498)], real=(0.49, 0.2, 0.015), radio_real=0.015)
    assert r["n"] == 3 and r["clase"] == "martillo" and r["temblor_mm"] < 2.0
    assert r["error_cm"] == [1.0, 0.0, 0.0] and r["error_total_cm"] == 1.0 and r["error_radio_mm"] == -2.0


def test_fundir_las_dos_camaras(tmp_path, monkeypatch):
    """Cada cámara ve un lado del mango: con los puntos de las dos juntos sale el radio y el agarre en su eje."""
    from test_herramientas_yolo import _cilindro
    monkeypatch.setenv("SKILL_SHIELD_REGISTRO_INTENTOS", "0")
    r, c = 0.015, np.array([0.45, -0.10, 0.015])
    Pc = _cilindro(c, (1.0, 0.0, 0.0), r, 0.12, (0.0, -0.4, 0.7), seed=1)       # la de cabeza, desde el robot
    Pa = _cilindro(c, (1.0, 0.0, 0.0), r, 0.12, (0.5, 0.5, 0.5), seed=2)        # la A, desde el otro lado
    mm = lambda P: np.round(P * 1000).astype(int).tolist()                       # noqa: E731
    t = TA.Tarea(dict(G), str(tmp_path), FR5Falso(), simulacro=True)
    f = t._fundir_camaras(dict(puntos=mm(Pc), puntos_mango=mm(Pc), con_mango=True),
                          dict(puntos=mm(Pa), puntos_mango=mm(Pa), con_mango=True))
    assert f is not None and f["radio_mango_m"] == pytest.approx(r, abs=0.002)
    assert np.linalg.norm(np.asarray(f["T_mundo"])[:3, 3] - c) < 0.005
    assert not f["de_pie"] and abs(f["eje_mango"][0]) > 0.98
    assert t._fundir_camaras(dict(puntos=mm(Pc)), dict(puntos=None)) is None


def test_holgura_de_la_mano_con_la_mesa_por_tramo(pl):
    """Agarre de verdad: en los tramos junto a la herramienta apoyada la mano lleva su propia holgura con la mesa
    (preagarre: HERRAMIENTA_HOLGURA_MESA_MANO; cerrada: puede tocarla, como la herramienta) y al salir del tramo
    vuelve la de siempre (HOLGURA_MESA_MANO)."""
    normal = (pl.holgura_mesa_mano, pl.holgura_dejada_de_pie)
    cerrada, abierta = pl._holguras_agarre_real()
    assert cerrada == pytest.approx(-2 * pl.margen_suave) and abierta == pl.herr_holgura_mesa_mano < pl.holgura_mesa_mano
    assert pl._holguras_mano() == normal
    with pl.con_mano("agarre", None, True, holgura_mesa=cerrada):
        assert pl._holguras_mano() == (cerrada, min(pl.holgura_dejada_de_pie, cerrada))
        with pl.con_mano("preagarre", None):                 # un tramo sin holgura propia: la de siempre
            assert pl._holguras_mano() == normal
        assert pl._holguras_mano()[0] == cerrada
    assert pl._holgura_mano is None and pl._holguras_mano() == normal
