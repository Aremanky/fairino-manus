"""
Planificador de la tarea = lo común (planificador_base.py) + herramientas (plan_herramienta.py) + pelotas
(plan_pelota.py).
"""
from skill_shield.autonomo.plan_herramienta import PlanHerramienta
from skill_shield.autonomo.plan_pelota import PlanPelota
from skill_shield.autonomo.planificador_base import PlanificadorBase


class Planificador(PlanHerramienta, PlanPelota, PlanificadorBase):
    """cadena: CadenaFR5 · cfg: dict con las claves de config · T_mundo_cam: calibración (para
    meter la cámara de cabeza como obstáculo). modelo / choque: para las pruebas."""
