"""cuRobo con la mano contra el propio brazo como lo exige choque_mano (sin cuRobo ni GPU).

· ajustar_propias: quita la mano de las parejas ignoradas con wrist1_Link (el giro del J4) y le da holgura de
  autocolisión, en el diccionario de la configuración (curobo_fr5/fr5_orca.yml) antes de crear el planificador.
· AUTONOMO_CUROBO_MANO_HOLGURA sigue valiendo con las esferas que hay en el repo: de las posturas en las que la mano
  queda a menos de AUTONOMO_TAREA_MANO_HOLGURA del giro del J4 (mallas del gemelo), cuRobo no deja pasar casi
  ninguna. Si se regeneran las esferas (python -m skill_shield.autonomo.curobo_fr5.robot) y esto falla, hay que
  volver a medir ese valor."""
import copy
import math
import os

import numpy as np
import pytest

yaml = pytest.importorskip("yaml")

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YML = os.path.join(RAIZ, "curobo_fr5", "fr5_orca.yml")


def _robot():
    with open(YML) as f:
        return yaml.safe_load(f)


def test_ajustar_propias_vuelve_a_mirar_la_mano_contra_el_J4():
    from skill_shield.autonomo.curobo_fr5.planificador import ajustar_propias
    r = _robot()
    k = r["kinematics"]
    assert "mano_mount" in k["self_collision_ignore"]["wrist1_Link"]           # así viene de robot.py
    antes = copy.deepcopy(k["self_collision_ignore"])
    vueltas = ajustar_propias(r, "mano_mount", 0.023)
    assert ("wrist1_Link", "mano_mount") in vueltas
    assert "mano_mount" not in k["self_collision_ignore"]["wrist1_Link"]
    assert "wrist1_Link" not in k["self_collision_ignore"].get("mano_mount", [])
    assert k["self_collision_buffer"]["mano_mount"] == pytest.approx(0.023)
    # lo demás, igual: la muñeca 2 y la 3 siguen sin mirarse contra la mano (van pegadas a ella)
    assert "mano_mount" in k["self_collision_ignore"]["wrist2_Link"]
    assert {a: b for a, b in k["self_collision_ignore"].items() if a != "wrist1_Link"} == \
        {a: b for a, b in antes.items() if a != "wrist1_Link"}
    assert ajustar_propias(r, "mano_mount", 0.01) == []                       # otra vez: nada que quitar,
    assert k["self_collision_buffer"]["mano_mount"] == pytest.approx(0.023)   # y la holgura no baja
    assert ajustar_propias({"kinematics": {}}, "mano_mount", 0.02) is None


def _esferas_al_dia(tmp_path):
    """¿Las esferas del repo son del robot de ahora? Lo mismo que mira robot.py: el URDF que sale del MJCF de ahora es
    igual que el que hay junto a fr5_orca.yml (si no, ./arrancar_nivel6.sh las vuelve a ajustar en el PC de la GPU)."""
    import config as cfg
    from skill_shield.autonomo.curobo_fr5.urdf import generar_urdf, posturas_por_defecto
    nuevo = generar_urdf(cfg.RUTA_XML, str(tmp_path / "fr5_orca.urdf"), raiz=RAIZ, posturas=posturas_por_defecto(cfg))
    with open(nuevo, "rb") as a, open(os.path.join(RAIZ, "curobo_fr5", "fr5_orca.urdf"), "rb") as b:
        return a.read() == b.read()


def test_la_holgura_de_config_cuadra_con_las_esferas_y_las_mallas(tmp_path):
    if not _esferas_al_dia(tmp_path):
        pytest.skip("las esferas de cuRobo (curobo_fr5/fr5_orca.yml) son de un gemelo anterior (p. ej. sin la brida "
                    "intermedia y la cámara de la muñeca, 10-dic): ./arrancar_nivel6.sh las vuelve a ajustar en el PC de "
                    "la GPU; después, esta prueba dice si AUTONOMO_CUROBO_MANO_HOLGURA sigue valiendo")
    import config as cfg
    from skill_shield.autonomo.choque_mano import ChoqueManoBrazo, _dist_arbol
    from skill_shield.teleop_fr5.cinematica import cargar_cadena
    c = cargar_cadena(cfg.RUTA_XML, verbose=False)
    k = _robot()["kinematics"]
    S = {l: (np.array([s["center"] for s in v]), np.array([s["radius"] for s in v]))
         for l, v in k["collision_spheres"].items()}
    ch = ChoqueManoBrazo(c, cfg.RUTA_XML, 0.05)
    i, arbol = ch.arboles["wrist1_Link"]
    P, G = ch.mano, ch._grueso["mano"]
    exigido = float(getattr(cfg, "AUTONOMO_TAREA_MANO_HOLGURA", 0.05))
    holgura = float(cfg.AUTONOMO_CUROBO_MANO_HOLGURA)
    rng = np.random.default_rng(3)
    cerca, se_cuela = 0, 0
    for _ in range(300):
        q = np.zeros(6)
        q[4], q[5] = rng.uniform(*c.limites[4]), rng.uniform(*c.limites[5])
        m = c.fk_marcos(q)
        malla = _dist_arbol(arbol, G, P, np.linalg.inv(m[i]) @ m[5], 0.4)
        if not math.isfinite(malla) or malla >= exigido:
            continue
        Cw, Rw = S["wrist1_Link"]
        Cm, Rm = S["mano_mount"]
        A = Cw @ m[i][:3, :3].T + m[i][:3, 3]
        B = Cm @ m[6][:3, :3].T + m[6][:3, 3]
        esferas = float((np.linalg.norm(A[:, None] - B[None], axis=2) - Rw[:, None] - Rm[None]).min())
        cerca += 1
        se_cuela += esferas >= holgura
    assert cerca > 50
    assert se_cuela <= 0.02 * cerca, f"{se_cuela} de {cerca} posturas con la mano pegada al J4 pasarían en cuRobo"
