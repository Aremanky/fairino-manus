"""
Destornillador TUMBADO en la caja blanca, con «Probar agarre» (laboratorio, 9-dic: plan_fallido_20261209_084202):
«no encuentro cómo poner la mano delante de la herramienta cruzando el mango: las 18 posturas de llegada que el brazo
sí alcanza fallan después · acercar a la herramienta: la mano bajaría de la mesa (por debajo de la pelota)».

Con el agarre de verdad la palma va a radio + 2,2 + 1,5 cm del eje del mango: el pulgar del preagarre y el borde de la
palma quedan a ~radio + 0,8 cm de la caja y, al cerrar, los dedos rodean el mango hasta ella. Se pedían los 2 cm
(+ 0,5) de HOLGURA_MESA_MANO, los de la pelota: con un mango de menos de ~1,7 cm de radio no salía nunca. Ahora la mano
lleva HERRAMIENTA_HOLGURA_MESA_MANO (1 cm) en preagarre y, cerrada, puede tocar la caja, como la herramienta.
El archivo es de antes de guardar el radio del mango: se usa el de la caja que vio la cámara (~1,2 cm).

    python -m pytest tests/test_herramienta_tumbada_9dic.py -q
"""
import json
import math
import os
import sys

import numpy as np
import pytest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "herramientas_diagnostico"))

CASO = os.path.join(RAIZ, "tests", "datos", "plan_destornillador_tumbado_9dic.npz")
RADIO = 0.012


def _planificador(**cambios):
    import config
    from skill_shield.autonomo import tarea as TA
    from skill_shield.teleop_fr5.cinematica import cargar_cadena
    G = {k: getattr(config, k) for k in dir(config) if k.isupper()}
    G.update(AUTONOMO_TAREA_PLANIFICADOR="propio", **cambios)
    d = dict(np.load(CASO, allow_pickle=False))
    info = json.loads(str(d["info"]))
    info["geo"].update(clase="destornillador")
    pl = TA.Planificador(cargar_cadena(G["RUTA_XML"], verbose=False), G, np.asarray(info["T_mundo_cam"], float))
    return TA, pl, d, info


@pytest.fixture(scope="module")
def caso():
    return _planificador()


def test_sale_probar_agarre_y_la_mano_no_baja_de_su_holgura(caso):
    TA, pl, d, info = caso
    from banco_planes import planificar
    plan = planificar(pl, d, info, RADIO)
    assert plan.nombre == "probar el agarre"
    T_h = np.asarray(d["T"], float).reshape(-1, 4, 4)[0]
    d_palma = plan.herramienta["d_palma"]
    assert d_palma == pytest.approx(RADIO + pl.palma_cara + pl.herr_holgura_palma)
    q = plan.fases[plan.agarre["i_bajar"]].qs[-1]
    assert np.linalg.norm(pl._palma(q) - T_h[:3, 3]) == pytest.approx(d_palma, abs=0.004)
    # la mano en preagarre (al acabar de acercarse) no se mete en la caja en la que está apoyada
    geo = info["geo"]
    T_c, semi = np.asarray(geo["T_caja"], float), np.abs(np.asarray(geo["caja"], float))
    z_caja = T_c[2, 3] - float(np.abs(T_c[2, :3]) @ semi)
    with pl.con_mano("preagarre", None):
        Tb = pl.c.fk_marcos(q)[5]
        P = pl._mano_pts @ Tb[:3, :3].T + Tb[:3, 3]
    encima = np.linalg.norm(P[:, :2] - T_c[:2, 3], axis=1) < 0.10
    assert P[encima, 2].min() > z_caja


def test_con_la_holgura_de_la_pelota_no_salia():
    """Lo que pasaba en el laboratorio: con 2 cm también en los tramos junto a la herramienta, ninguna llegada vale."""
    TA, pl, d, info = _planificador(AUTONOMO_TAREA_HERRAMIENTA_HOLGURA_MESA_MANO=0.02)
    pl._holguras_agarre_real = lambda: (pl.holgura_mesa_mano, pl.holgura_mesa_mano)
    from banco_planes import planificar
    with pytest.raises(TA.ErrorPlan, match="bajaría de la mesa"):
        planificar(pl, d, info, RADIO)


# ── 9-dic, 09:34: el mango apuntando hacia fuera del robot, a 0,94 m del hombro ──
# «no encuentro cómo poner la mano delante de la herramienta cruzando el mango: casi siempre chocaría (el brazo choca
# con columna)». De 394 posturas, en 198 el brazo no llegaba, en 150 la muñeca se pasaba de sus límites y solo 1 daba
# con la columna: el mensaje contaba la más «avanzada» como si fuera lo de siempre. Con el mango en la línea hombro →
# herramienta, cruzarlo obliga a llevar la mano de lado; girándola 45-90° salía en el mismo sitio.
CASO_FUERA = os.path.join(RAIZ, "tests", "datos", "plan_destornillador_mango_hacia_fuera_9dic.npz")


def _caso_de(ruta, **cambios):
    import config
    from skill_shield.autonomo import tarea as TA
    from skill_shield.teleop_fr5.cinematica import cargar_cadena
    G = {k: getattr(config, k) for k in dir(config) if k.isupper()}
    G.update(AUTONOMO_TAREA_PLANIFICADOR="propio", **cambios)
    d = dict(np.load(ruta, allow_pickle=False))
    info = json.loads(str(d["info"]))
    pl = TA.Planificador(cargar_cadena(G["RUTA_XML"], verbose=False), G, np.asarray(info["T_mundo_cam"], float))
    return TA, pl, d, info


def _caso_fuera(**cambios):
    return _caso_de(CASO_FUERA, **cambios)


def test_mango_hacia_fuera_se_coge_en_diagonal():
    TA, pl, d, info = _caso_fuera()
    from banco_planes import planificar
    plan = planificar(pl, d, info)                       # el archivo ya trae el radio del mango y «probar agarre»
    assert plan.nombre == "probar el agarre" and any("diagonal" in a for a in pl.avisos)
    q = plan.fases[plan.agarre["i_bajar"]].qs[-1]
    z_mano = pl.c.fk_marcos(q)[6][:3, 2]                  # +Z de mano_mount: a lo ancho de la palma
    eje = np.asarray(info["geo"]["eje_mango"], float)
    cruce = np.degrees(np.arccos(min(1.0, abs(float(z_mano @ eje)) / np.linalg.norm(eje))))
    assert cruce <= math.degrees(pl.herr_giro_reserva) + 10.0        # sigue cruzando la palma, algo en diagonal


def test_mango_hacia_fuera_sin_diagonal_dice_lo_que_pasa():
    TA, pl, d, info = _caso_fuera(AUTONOMO_TAREA_HERRAMIENTA_GIRO_RESERVA_DEG=0)
    from banco_planes import planificar
    with pytest.raises(TA.ErrorPlan) as e:
        planificar(pl, d, info)
    txt = str(e.value)
    assert "casi siempre" not in txt and "el brazo no llega (" in txt and " posturas)" in txt
    assert "El mango apunta casi hacia el robot" in txt and "del hombro" in txt


def test_no_encuentro_cuenta_lo_que_pasa_en_la_mayoria(caso):
    from collections import Counter
    TA, pl, d, info = caso
    r = Counter({"el brazo no llega": 198, "la muñeca tendría que doblarse más de lo que permiten sus límites (J4-J6)": 150,
                 "el brazo tendría que salirse de sus límites (J1-J3)": 45, "chocaría (el brazo choca con columna)": 1})
    txt = str(pl._no_encuentro("cogerla", (r, Counter())))
    assert txt.startswith("no encuentro cómo cogerla: el brazo no llega (198 de 394 posturas) · la muñeca")
    assert txt.endswith("la que más cerca estuvo: chocaría (el brazo choca con columna) (1)")


# ── 9-dic, 10:54: la cámara dio el eje del mango a 0,9 cm de la caja con 1,4 cm de radio ──
# El mango quedaba «metido» medio centímetro en la caja: la palma bajaba de más y, aun con el destornillador de través
# al robot, ninguna llegada pasaba sin tocar la mesa. Tumbada, el eje está como poco a un radio de donde se apoya.
CASO_BAJO = os.path.join(RAIZ, "tests", "datos", "plan_destornillador_eje_bajo_9dic.npz")


def test_eje_del_mango_a_un_radio_del_apoyo():
    from banco_planes import geo_guardada
    from skill_shield.autonomo.planificador_base import _puntos_caja
    TA, pl, d, info = _caso_de(CASO_BAJO)
    geo = geo_guardada(info["geo"])
    T0 = np.asarray(d["T"], float).reshape(-1, 4, 4)[0]
    c, s = math.cos(math.pi / 2), math.sin(math.pi / 2)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def girar(T):                                        # de través al robot: 90° en planta alrededor del agarre
        T = np.asarray(T, float)
        out = np.eye(4)
        out[:3, :3] = Rz @ T[:3, :3]
        out[:3, 3] = Rz @ (T[:3, 3] - T0[:3, 3]) + T0[:3, 3]
        return out
    geo = dict(geo, T_caja=girar(geo["T_caja"]), eje_mango=Rz @ np.asarray(geo["eje_mango"], float))
    pl.poner_mapa(np.asarray(d["mapa"], float).reshape(-1, 3), float(d["res"]), [(geo["T_caja"][:3, 3], 0.09)])
    plan = pl.planificar_solo_coger(np.asarray(d["q"], float), girar(T0), geo)
    assert any("lo pongo a un radio" in a for a in pl.avisos)
    z_fondo = float(_puntos_caja(geo["T_caja"], np.abs(np.asarray(geo["caja"], float)), pl.herr_paso)[:, 2].min())
    p = T0[:3, 3].copy()
    p[2] = z_fondo + geo["radio"]
    q = plan.fases[plan.agarre["i_bajar"]].qs[-1]
    assert np.linalg.norm(pl._palma(q) - p) == pytest.approx(plan.herramienta["d_palma"], abs=0.004)
