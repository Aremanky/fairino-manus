"""Caja negra: lo del robot (pose, fase), el plan y lo de la cámara de los últimos segundos, guardados al fallar."""
import json
import os
import sys

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

from skill_shield.autonomo.caja_negra import CajaNegraCamara, CajaNegraRobot  # noqa: E402
from skill_shield.autonomo.planificador_base import Fase, Plan  # noqa: E402


def test_robot_y_camara_en_la_misma_carpeta(tmp_path):
    cr = CajaNegraRobot(str(tmp_path), segundos=1.0, hz=10.0, max_carpetas=2)
    for k in range(30):                                  # 3 s: se quedan los últimos ~1 s
        cr.apuntar(100.0 + 0.1 * k, q_real=np.zeros(6) + k, fase="Acercar la mano", estado="ejecutando")
    plan = Plan(np.zeros(6), [Fase("Ir", np.zeros((2, 6))), Fase("Cerrar", mano="agarre")])
    ruta = cr.guardar("No la tengo (táctiles: no)", plan, dict(reintentos=1))
    regs = [json.loads(x) for x in open(os.path.join(ruta, "robot.jsonl"))]
    assert 9 <= len(regs) <= 11 and regs[-1]["q_real"][0] == 29.0
    p = json.load(open(os.path.join(ruta, "plan.json")))
    assert [f["nombre"] for f in p["fases"]] == ["Ir", "Cerrar"] and p["extra"]["reintentos"] == 1
    assert cr.peticion["ruta"] == ruta
    cam = CajaNegraCamara("cabeza", segundos=1.0, hz=5.0)
    img = np.zeros((48, 64, 3), np.uint8)
    for k in range(20):
        cam.apuntar(100.0 + 0.1 * k, img, np.full((40, 64), 900, np.uint16), [dict(nombre="Martillo", id=500)])
    cam.guardar(ruta)
    d = os.path.join(ruta, "cam_cabeza")
    lineas = [json.loads(x) for x in open(os.path.join(d, "detecciones.jsonl"))]
    assert 5 <= len(lineas) <= 6 and os.path.exists(os.path.join(d, "0000_color.jpg"))
    assert os.path.exists(os.path.join(d, "0000_prof.png")) and lineas[0]["lista"][0]["nombre"] == "Martillo"
    assert not cam.mirar_peticion({"caja_negra": None}) and cam.id_hecho is None
    for _ in range(3):                                   # solo se guardan las últimas max_carpetas
        cr.guardar("otro", plan)
    assert len(os.listdir(os.path.join(str(tmp_path), "diagnosticos", "caja_negra"))) == 2
