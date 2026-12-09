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
