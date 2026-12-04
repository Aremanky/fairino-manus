"""
Banco de agarres en el gemelo de MuJoCo, con la física de verdad.

El taladro de pie en su peana (escenario [4]) y el mismo planificador y ejecutor del modo autónomo: para cada intento,
la empuñadura «medida» con un error al azar de ±ruido (como la cámara), plan de «Probar agarre» (cogerlo de lado,
levantarlo y dejarlo), ejecución en la física (brazo por posición, mano con sus actuadores cerrando hasta la postura de
cierre del catálogo) y se mira si el taladro ha subido CON la mano. NUNCA con TALADRO_ASISTENCIA_AGARRE (el taladro
pesa lo que pesa): se apaga aquí y se comprueba en cada paso que nadie se lo quita.

    python herramientas_diagnostico/banco_agarres.py                          # 20 intentos, ±1 cm
    python herramientas_diagnostico/banco_agarres.py -n 50 --ruido 0.02 --semilla 3
    python herramientas_diagnostico/banco_agarres.py --guardar antes.json     # y luego --comparar antes.json tras un cambio

Necesita MuJoCo (el venv del proyecto). Sin robot ni cámara.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)


def caja_taladro(modelo, mujoco):
    """(centro, semilados) de la caja del taladro en SU marco, con sus geoms de choque (para la planificación)."""
    b = mujoco.mj_name2id(modelo, mujoco.mjtObj.mjOBJ_BODY, "taladro")
    P = []
    for g in range(modelo.ngeom):
        if modelo.geom_bodyid[g] != b or modelo.geom_contype[g] == 0 and modelo.geom_conaffinity[g] == 0:
            continue
        c, r = modelo.geom_pos[g], float(np.max(modelo.geom_size[g]))
        P += [c - r, c + r]
    P = np.array(P) if P else np.array([[-0.05, -0.03, -0.09], [0.09, 0.03, 0.09]])
    lo, hi = P.min(0), P.max(0)
    return (lo + hi) / 2.0, (hi - lo) / 2.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=20, help="intentos")
    ap.add_argument("--ruido", type=float, default=0.01, help="error de la medida de la empuñadura, ± m en x, y, z")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--guardar", help="guardar los resultados en este json")
    ap.add_argument("--comparar", help="comparar con los de un json guardado antes")
    a = ap.parse_args()

    import config as C
    C.TALADRO_ASISTENCIA_AGARRE = False                  # NUNCA la asistencia: el taladro pesa lo que pesa
    import mujoco
    from skill_shield.simulacion import entorno_taladro as ET
    ET.TALADRO_ASISTENCIA_AGARRE = False
    import skill_shield.autonomo.tarea as TA
    from skill_shield.autonomo.catalogo_agarre import cargar, datos_clase
    from skill_shield.hardware.fr5_servo import sincronizar_mujoco
    from skill_shield.teleop_fr5.cinematica import cargar_cadena

    G = {k: getattr(C, k) for k in dir(C) if k.isupper()}
    modelo = mujoco.MjModel.from_xml_path(C.RUTA_XML)
    datos = mujoco.MjData(modelo)
    jid = [mujoco.mj_name2id(modelo, mujoco.mjtObj.mjOBJ_JOINT, j) for j in C.ARM_JOINTS]
    qpos_idx = [modelo.jnt_qposadr[j] for j in jid]
    dof_idx = [modelo.jnt_dofadr[j] for j in jid]
    ctrl_idx = [mujoco.mj_name2id(modelo, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}") for j in C.ARM_JOINTS]
    if min(ctrl_idx) < 0:
        ctrl_idx = list(range(6))
    env = ET.EntornoTaladro(modelo, datos)
    if not env.disponible:
        raise SystemExit("El escenario del taladro no está en el MJCF: fairino_mjcf.xml tiene que incluir "
                         "escena_taladro.xml.")
    g_emp = mujoco.mj_name2id(modelo, mujoco.mjtObj.mjOBJ_GEOM, "taladro_col_empunadura")
    c_caja, semi = caja_taladro(modelo, mujoco)
    cadena = cargar_cadena(C.RUTA_XML, verbose=False)
    pl = TA.Planificador(cadena, G)
    pos = dict(abierta=TA._postura_cfg(G, "AUTONOMO_TAREA_MANO_ABIERTA", TA.MANO_ABIERTA),
               agarre=TA._postura_cfg(G, "AUTONOMO_TAREA_MANO_AGARRE", TA.MANO_AGARRE),
               preagarre=TA._postura_cfg(G, "AUTONOMO_TAREA_MANO_PREAGARRE", TA.MANO_PREAGARRE))
    cat = datos_clase(cargar(), "taladro")
    off = int(getattr(C, "OFFSET_MANO", 6))
    rep = getattr(C, "AUTONOMO_GEMELO_REPOSO_DEG", None)
    reposo = np.radians(rep) if rep is not None else np.asarray(getattr(C, "POSICION_STANDBY_BRAZO", [0.0] * 6))
    vel, acel = math.radians(float(G.get("AUTONOMO_TAREA_VEL_DEG_S", 15.0))), math.radians(30.0)
    n_sub = max(1, int(round(0.01 / modelo.opt.timestep)))
    rng = np.random.default_rng(a.semilla)
    res = []

    def paso_fisica(q_brazo, mano):
        datos.ctrl[ctrl_idx] = q_brazo
        for k, v in mano.items():
            if off + int(k) < modelo.nu:
                datos.ctrl[off + int(k)] = float(v)
        for _ in range(n_sub):
            mujoco.mj_step(modelo, datos)
        assert modelo.body_gravcomp[env.b_taladro] == 0.0, "¡alguien ha puesto la asistencia del taladro!"

    for i in range(a.n):
        t0 = time.monotonic()
        mujoco.mj_resetData(modelo, datos)
        sincronizar_mujoco(modelo, datos, reposo, qpos_idx, dof_idx, ctrl_idx)
        env.mostrar(modelo, datos)
        for _ in range(50):                               # que se asiente en la peana (0,5 s)
            paso_fisica(reposo, pos["abierta"])
        p_emp = datos.geom_xpos[g_emp].copy()
        eje = datos.geom_xmat[g_emp].reshape(3, 3)[:, 2].copy()
        eje = eje if eje[2] >= 0 else -eje
        r_emp = float(modelo.geom_size[g_emp][0])
        err = rng.uniform(-a.ruido, a.ruido, 3)
        T_h = np.eye(4)
        T_h[:3, 3] = p_emp + err                          # lo que «mide la cámara»: agarre en el eje, z arriba
        Rb = datos.xmat[env.b_taladro].reshape(3, 3)
        T_c = np.eye(4)
        T_c[:3, :3] = Rb
        T_c[:3, 3] = datos.xpos[env.b_taladro] + Rb @ c_caja + err
        geo = dict(caja=semi.tolist(), T_caja=T_c, punta=True, de_pie=bool(abs(eje[2]) > math.cos(math.radians(35))),
                   eje_mango=eje.tolist(), radio=r_emp, clase="taladro", agarre=cat)
        z0 = float(datos.xpos[env.b_taladro][2])
        r = dict(i=i, error_medida_cm=(100 * err).round(1).tolist())
        try:
            plan = pl.planificar_solo_coger(datos.qpos[qpos_idx].copy(), T_h, geo)
        except TA.ErrorPlan as e:
            res.append(dict(r, ok=False, motivo=f"sin plan: {str(e)[:120]}", s=round(time.monotonic() - t0, 1)))
            print(f"{i:3d} ✗ sin plan ({str(e)[:90]})")
            continue
        ej = TA.Ejecutor(plan, pos, vel, acel, mano_ini=pos["abierta"], fk_palma=pl._palma)
        i_chk = [f.nombre for f in plan.fases].index("Comprobar que la tengo")
        dz = None
        while not ej.terminado:
            ej.avanzar(0.01)
            paso_fisica(ej.q(), ej.mano())
            if dz is None and ej.i >= i_chk:              # ya levantado: ¿ha subido con la mano?
                dz = float(datos.xpos[env.b_taladro][2]) - z0
                palma = pl._palma(ej.q())
                cerca = float(np.linalg.norm(datos.geom_xpos[g_emp] - palma))
        ok = dz is not None and dz >= 0.6 * pl.herr_levantar and cerca < 0.08
        caido = float(datos.xpos[env.b_taladro][2]) < z0 - 0.05
        motivo = None if ok else ("se cae" if caido else "no sube con la mano" if dz is not None else "?")
        res.append(dict(r, ok=bool(ok), subio_cm=None if dz is None else round(100 * dz, 1), motivo=motivo,
                        s=round(time.monotonic() - t0, 1)))
        print(f"{i:3d} {'✓' if ok else '✗'} subió {100 * (dz or 0):.1f} cm · error de medida {r['error_medida_cm']} cm"
              + (f" · {motivo}" if motivo else ""))

    n_ok = sum(x["ok"] for x in res)
    print(f"\nAgarres buenos: {n_ok}/{len(res)} ({100 * n_ok / max(len(res), 1):.0f} %) con ±{100 * a.ruido:.1f} cm de error"
          " de medida y SIN asistencia")
    motivos = {}
    for x in res:
        if not x["ok"]:
            k = (x["motivo"] or "?").split(":")[0]
            motivos[k] = motivos.get(k, 0) + 1
    for k, v in sorted(motivos.items(), key=lambda kv: -kv[1]):
        print(f"   {v} × {k}")
    if a.guardar:
        with open(a.guardar, "w", encoding="utf-8") as f:
            json.dump(dict(ruido=a.ruido, semilla=a.semilla, resultados=res), f, indent=1, ensure_ascii=False)
    if a.comparar:
        antes = json.load(open(a.comparar, encoding="utf-8"))["resultados"]
        n_a = sum(x["ok"] for x in antes)
        print(f"Antes: {n_a}/{len(antes)} · ahora: {n_ok}/{len(res)}")


if __name__ == "__main__":
    main()
