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
CAM_A_MESA = os.path.join(RAIZ, "tests", "datos", "camara_a_mesa_9dic.json")   # la cámara A cuando estaba en la mesa
RADIO = 0.012


def _planificador(**cambios):
    import config
    from skill_shield.autonomo import tarea as TA
    from skill_shield.teleop_fr5.cinematica import cargar_cadena
    G = {k: getattr(config, k) for k in dir(config) if k.isupper()}
    # (los casos del 9-dic se grabaron con la cámara A FIJA en la mesa, junto a la zona de agarre: un obstáculo más.
    # El 10-dic pasó a la muñeca; su calibración de la mesa se guarda en tests/datos/ para estos casos)
    G.update(AUTONOMO_TAREA_PLANIFICADOR="propio", AUTONOMO_CAM_A_MONTAJE="mesa", AUTONOMO_CAM_A_CALIB_ARCHIVO=CAM_A_MESA,
             **cambios)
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
    # (los casos del 9-dic se grabaron con la cámara A FIJA en la mesa, junto a la zona de agarre: un obstáculo más.
    # El 10-dic pasó a la muñeca; su calibración de la mesa se guarda en tests/datos/ para estos casos)
    G.update(AUTONOMO_TAREA_PLANIFICADOR="propio", AUTONOMO_CAM_A_MONTAJE="mesa", AUTONOMO_CAM_A_CALIB_ARCHIVO=CAM_A_MESA,
             **cambios)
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
    import re
    assert "casi siempre" not in txt and re.search(r"\d+ de \d+", txt)      # cuántas y de cuántas, no «casi siempre»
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


# ── 9-dic, 11:53: J4-J6 con los límites de la teleoperación, los dedos sin poder rozar la caja y la escena fija ──
# Con los límites «humanos» de la muñeca (FR5_LIMITES_BLANDOS_DEG) el 94 % de las formas de coger el destornillador se
# descartaban por J4-J6. En el modo autónomo, J4-J6 llevan los del FR5 (AUTONOMO_FR5_LIMITES_DEG) y una zona prohibida
# medida con los sliders (J5 150-170° con J6 30-105°: la mano da con el giro del J4; el 10-dic se añaden la de la brida
# y la cámara de la muñeca y el espejo de esta con J5 negativo). Al cogerla, los dedos pueden rozar
# el apoyo; y una tapa de la escena fija que atraviesa la herramienta se baja en el plan.
CASO_1153 = os.path.join(RAIZ, "tests", "datos", "plan_destornillador_1153_9dic.npz")


def test_limites_del_modo_autonomo_y_zona_prohibida():
    import config
    from skill_shield.hardware.fr5_servo import en_zona_prohibida, limites_autonomo_deg
    zonas = config.FR5_ZONAS_PROHIBIDAS_DEG
    # la de la mano (medida): J5 150-170° con J6 30-105°
    assert en_zona_prohibida([0, 0, 0, 0, 160, 40], zonas) and not en_zona_prohibida([0, 0, 0, 0, 160, 20], zonas)
    assert not en_zona_prohibida([0, 0, 0, 0, 140, 40], zonas)
    assert list(en_zona_prohibida(np.array([[0, 0, 0, 0, 155, 31], [0, 0, 0, 0, 171, 40]]), zonas)) == [True, False]
    # 10-dic: la brida y la cámara de la muñeca (|J5| ≥ 130° con J6 55-175°) y el espejo de la de la mano
    assert en_zona_prohibida([0, 0, 0, 0, 140, 120], zonas) and en_zona_prohibida([0, 0, 0, 0, -140, 120], zonas)
    assert not en_zona_prohibida([0, 0, 0, 0, 120, 120], zonas) and not en_zona_prohibida([0, 0, 0, 0, 140, -60], zonas)
    assert en_zona_prohibida([0, 0, 0, 0, -160, 40], zonas) and not en_zona_prohibida([0, 0, 0, 0, -160, 20], zonas)
    assert limites_autonomo_deg({"FR5_LIMITES_BLANDOS_DEG": [(0, 1)] * 6, "AUTONOMO_FR5_LIMITES_DEG": None}) == [(0, 1)] * 6
    TA, pl, d, info = _caso_de(CASO_1153)
    lo, hi = np.degrees(pl._lim_herr[0]), np.degrees(pl._lim_herr[1])
    assert lo[3] < -200 and lo[4] < -160 and hi[4] > 160                 # herramientas: J4-J6 sin los de teleoperación
    assert np.degrees(pl.lo)[3] > -110 and np.degrees(pl.lo)[4] > 0        # la pelota y lo demás, como antes
    with pl.con_limites_herramienta():
        assert np.allclose(pl.lo, pl._lim_herr[0])
    m = pl.motivo(np.radians([126.0, -58.0, 93.0, -1.0, 160.0, 60.0]))
    assert m is not None and "zona prohibida" in m


def test_1153_sale_con_la_muneca_del_fr5():
    from banco_planes import planificar
    TA, pl, d, info = _caso_de(CASO_1153)
    plan = planificar(pl, d, info)
    assert plan.nombre == "probar el agarre"
    TA, pl, d, info = _caso_de(CASO_1153, AUTONOMO_FR5_LIMITES_DEG=None)   # con los de la teleoperación, no salía
    with pytest.raises(TA.ErrorPlan, match="J4-J6"):
        planificar(pl, d, info)


def test_los_dedos_pueden_rozar_el_apoyo():
    """10:54 (el eje a 0,9 cm de la caja con 1,4 cm de radio), tal como estaba: sale si los dedos pueden rozar la caja."""
    from banco_planes import planificar
    TA, pl, d, info = _caso_de(CASO_BAJO)
    dedos = pl._dedos_postura("preagarre")
    assert 30 < int(dedos.sum()) < len(dedos) // 2                     # falanges y yemas, no la palma ni el antebrazo
    planificar(pl, d, info)
    with pl.con_mano("preagarre", None, holgura_mesa=0.01, holgura_dedos=-0.01):
        assert pl._holgura_dedos == -0.01 and pl._mano_dedos is not None
    assert pl._mano_dedos is None and pl._holgura_dedos is None
    TA, pl, d, info = _caso_de(CASO_BAJO, AUTONOMO_TAREA_HERRAMIENTA_DEDOS_EN_APOYO_M=-0.015)   # como la palma: no
    with pytest.raises(TA.ErrorPlan):
        planificar(pl, d, info)


def test_tapa_de_la_escena_fija_que_atraviesa_la_herramienta():
    from banco_planes import geo_guardada
    from skill_shield.autonomo.planificador_base import _puntos_caja

    def plan(bajar):
        TA, pl, d, info = _caso_de(CASO_1153)
        geo = geo_guardada(info["geo"])
        T0 = np.asarray(d["T"], float).reshape(-1, 4, 4)[0]
        M, res = np.asarray(d["mapa"], float).reshape(-1, 3), float(d["res"])
        excl = [(np.asarray(e[:3], float), float(e[3])) for e in np.asarray(d["excluir"], float).reshape(-1, 4)]
        pl.poner_mapa(M, res, excl)
        z_fondo = float(_puntos_caja(geo["T_caja"], np.abs(np.asarray(geo["caja"], float)), pl.herr_paso)[:, 2].min())
        x, y = T0[0, 3], T0[1, 3]
        poli = np.array([[x - 0.15, y - 0.15], [x + 0.15, y - 0.15], [x + 0.15, y + 0.15], [x - 0.15, y + 0.15]])
        pl._tapas_fijas = [(z_fondo + 0.012, poli)]           # la tapa escaneada 1,2 cm más alta: tapa el mango
        pl.poner_mapa(M, res, excl)
        if not bajar:
            pl._tapas_que_atraviesan = lambda c, r: []
        return TA, pl, pl.planificar_solo_coger(np.asarray(d["q"], float), T0, geo)
    TA, pl, _ = plan(True)
    assert any("tapándola" in a for a in pl.avisos)
    with pytest.raises(TA.ErrorPlan):
        plan(False)
