"""
Vídeo HD en la web y los dos fallos de planificar que salían en la sala, sin robot ni cámaras:

    python -m pytest tests/test_revision_2dic.py -q

  · camara.imagen_web_hd: la HD del ISP con lo pintado (a 640x480) encima, sin perder el detalle de debajo.
  · «No veo el punto de dejada»: si la cabeza no ve un marcador y la cámara A sí, se usa el de la A; si no lo ve
    ninguna, el aviso dice qué hacer.
  · «La cámara A no ve esta pelota»: el aviso dice POR QUÉ (no la ve, la ve lejos de la cabeza = calibración, no
    estable o medida vieja) y queda en intentos.jsonl.
"""
import json
import os
import sys
import time

import cv2
import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

import config                                                        # noqa: E402
from skill_shield.autonomo import tarea as TA                        # noqa: E402
from skill_shield.autonomo.camara import imagen_web_hd               # noqa: E402
from skill_shield.autonomo.camara_a import por_que_no_pelota         # noqa: E402

G = {k: getattr(config, k) for k in dir(config) if k.isupper()}
GA = dict(G, AUTONOMO_TAREA_MOVER_MANO=False, AUTONOMO_CAM_A=True, AUTONOMO_CAM_A_OBLIGATORIA=True)
T_A = np.eye(4)
T_A[:3, 3] = [0.35, -0.95, 0.15]
BOLA = np.array([0.45, -0.84, 0.14])


def _T(p):
    T = np.eye(4)
    T[:3, 3] = p
    return T


def _pel(p, id_=100, estable=True, edad=0.0):
    return dict(id=id_, nombre="Pelota roja", tipo="pelota", estable=estable, diametro_m=0.065, edad_s=edad,
                T_mundo=_T(p).tolist())


def _marca(tipo, p, id_):
    return dict(id=id_, nombre=tipo, tipo=tipo, estable=True, edad_s=0.0, T_mundo=_T(p).tolist())


# ── vídeo HD de la web ────────────────────────────────────────────────────────────────────────
def test_imagen_web_hd():
    rng = np.random.default_rng(0)
    hd = rng.integers(0, 255, (1014, 1352, 3), dtype=np.uint8)              # «detalle» fino en la HD
    limpia = cv2.resize(hd, (640, 480), interpolation=cv2.INTER_AREA)
    pintada = limpia.copy()
    cv2.line(pintada, (100, 100), (500, 100), (0, 255, 0), 3)
    sombra = pintada.copy()
    cv2.rectangle(sombra, (100, 250), (300, 400), (0, 0, 255), -1)
    pintada = cv2.addWeighted(sombra, 0.3, pintada, 0.7, 0)                # relleno semitransparente
    web = imagen_web_hd(hd, limpia, pintada, 1280)
    assert web.shape == (960, 1280, 3)
    assert web[200, 600, 1] > 200 and web[200, 600, 0] < 60                 # la línea verde se ve (100 px → 200)
    ref = cv2.resize(hd, (1280, 960), interpolation=cv2.INTER_AREA)
    lejos = np.abs(web[700:900, 800:1200].astype(int) - ref[700:900, 800:1200].astype(int)).max()
    assert lejos == 0                                                       # donde no hay nada pintado, la HD tal cual
    zona = web[600:780, 250:550].astype(int)                                # dentro del relleno: sigue el detalle
    assert zona.std() > 30 and zona[..., 2].mean() > ref[600:780, 250:550, 2].mean()
    assert imagen_web_hd(hd, limpia, limpia, 1280).shape == (960, 1280, 3)  # sin nada pintado


# ── por qué la cámara A no vale ──────────────────────────────────────────────────────────────
def test_por_que_no_pelota():
    assert "no ve ninguna pelota" in por_que_no_pelota([], BOLA, 0.10)
    assert "a 14 cm" in por_que_no_pelota([_pel(BOLA + [0.14, 0, 0])], BOLA, 0.10)
    assert "calibraci" in por_que_no_pelota([_pel(BOLA + [0.14, 0, 0])], BOLA, 0.10)
    assert "estable" in por_que_no_pelota([_pel(BOLA, estable=False)], BOLA, 0.10)
    assert "hace 0.9 s" in por_que_no_pelota([_pel(BOLA, edad=0.9)], BOLA, 0.10, 0.5)


class _PlanFalso:
    avisos = []

    def poner_mapa(self, *a, **k):
        raise TA.ErrorPlan("solo se mira la medida")


def _orden(ctx, g=GA, raiz="."):
    t = TA.Tarea(g, raiz, None, simulacro=True, fabrica_planificador=_PlanFalso)
    q = np.radians([93.0, -17.0, 53.0, 43.0, 105.0, 25.0])
    t.orden({"tarea": dict(accion="planificar", id="p1")}, lambda: dict(ctx, q_real=q))
    t0 = time.monotonic()
    while t.estado == "planificando" and time.monotonic() - t0 < 10:
        time.sleep(0.02)
        t.paso(0.0, q, False)
    return t


def test_la_pelota_sin_a_dice_por_que(tmp_path, monkeypatch):
    monkeypatch.setenv("SKILL_SHIELD_REGISTRO_INTENTOS", "1")
    lista = [_pel(BOLA), _marca("punto_dejada", [0.15, -0.45, -0.15], 22)]
    t = _orden(dict(herramientas=lista, objetivo_id=100, mapa=None,
                    herramientas_a=[_pel(BOLA + [0.14, 0, 0], 105)], T_mundo_cam_a=T_A), raiz=str(tmp_path))
    assert t.estado == "error" and "a 14 cm" in t.texto and "calibraci" in t.texto, t.texto
    regs = [json.loads(l) for f in tmp_path.rglob("intentos.jsonl") for l in open(f)]
    assert any(r.get("evento") == "fin" and "14 cm" in r.get("motivo_cam_a", "") for r in regs), regs


def test_dejada_de_la_camara_a():
    lista = [_pel(BOLA)]                                                    # la cabeza no ve el punto de dejada
    ctx = dict(herramientas=lista, objetivo_id=100, mapa=None, T_mundo_cam_a=T_A,
               herramientas_a=[_pel(BOLA + [0.01, 0, 0], 105), _marca("punto_dejada", [0.15, -0.45, -0.15], 22)])
    t = _orden(ctx)
    assert "No veo" not in (t.texto or ""), t.texto
    assert np.allclose(t._datos_plan["T"][-1][:3, 3], [0.15, -0.45, -0.15])


def test_sin_dejada_en_ninguna_dice_que_hacer():
    t = _orden(dict(herramientas=[_pel(BOLA)], objetivo_id=100, mapa=None, T_mundo_cam_a=T_A,
                    herramientas_a=[_pel(BOLA, 105)]))
    assert t.estado == "error" and "punto de dejada" in t.texto and "ni la cámara de cabeza ni la A" in t.texto
    assert "entero" in t.texto
