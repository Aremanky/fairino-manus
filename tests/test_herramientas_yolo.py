"""(30-nov) Herramientas con YOLO (skill_shield/autonomo/herramientas_yolo.py) sin cámara, sin GPU y sin ultralytics:
un «modelo» de mentira devuelve máscaras dibujadas a mano sobre una escena sintética (cámara mirando la mesa desde
arriba a 1 m), y se comprueba la geometría (agarre en el mango, eje, tamaño, z hacia arriba), el seguimiento, los
umbrales por clase, la caja para el mapa y el formato de la lista (el mismo que las de ArUco)."""
import time

import numpy as np
import pytest

from skill_shield.autonomo.herramientas_yolo import DetectorYOLO, ID_BASE, geometria, mangos_de, puntos_mascara

H, W = 480, 640
K = np.array([[500.0, 0, 320.0], [0, 500.0, 240.0], [0, 0, 1.0]])
# cámara a 1 m sobre la mesa (z = 0), mirando hacia abajo: x_cam = x_mundo, y_cam = −y_mundo, z_cam = −z_mundo
T_MUNDO_CAM = np.array([[1.0, 0, 0, 0], [0, -1.0, 0, 0], [0, 0, -1.0, 1.0], [0, 0, 0, 1.0]])
ALTO = 0.02                                   # la herramienta sobresale 2 cm de la mesa


def _rect(u0, u1, v0, v1):
    m = np.zeros((H, W), bool)
    m[v0:v1, u0:u1] = True
    return m


def _escena(mascaras):
    """Profundidad (mm): la mesa a 1 m y lo que tapan las máscaras, 2 cm más cerca."""
    prof = np.full((H, W), 1000, np.uint16)
    for m in mascaras:
        prof[m] = int(1000 * (1.0 - ALTO))
    return prof


class Falso:
    def __init__(self, dets):
        self.dets = dets

    def inferir(self, img):
        return self.dets


def _detector(dets, calibrado=True, **extra):
    g = dict(CALIB_ROBOT_ARCHIVO="/no/existe/camara_robot.json", AUTONOMO_YOLO_N_ESTABLE=3,
             AUTONOMO_YOLO_CONF_CLASE={"taladro": 0.8})
    g.update(extra)
    d = DetectorYOLO(g, "/tmp", modelo=Falso(dets), hilo=False)
    d.T_mundo_cam = T_MUNDO_CAM.copy() if calibrado else None
    return d


HERR = _rect(200, 440, 232, 248)              # 240 px a lo largo de u (= x del mundo), 16 px de ancho
MANGO = _rect(200, 290, 232, 248)             # el mango a la izquierda
IMG = np.zeros((H, W, 3), np.uint8)


def test_agarre_en_el_mango_eje_y_tamano():
    d = _detector([("destornillador", 0.9, HERR), ("mango", 0.8, MANGO)])
    prof = _escena([HERR])
    t = 1000.0
    for i in range(4):
        d.paso(IMG, prof, K, None, ahora=t + 0.1 * i)
    (h,) = d.lista(ahora=t + 0.35)
    assert h["tipo"] == "herramienta" and h["fuente"] == "yolo" and h["id"] == ID_BASE
    assert h["nombre"] == "Destornillador" and h["estable"] and h["con_mango"]
    T = np.asarray(h["T_mundo"])
    z = 1.0 - ALTO
    u_mango = (200 + 289) / 2
    assert T[0, 3] == pytest.approx((u_mango - 320) / 500 * z, abs=0.01)     # centro del mango
    assert T[1, 3] == pytest.approx(0.0, abs=0.01)
    assert T[2, 3] == pytest.approx(ALTO, abs=0.003)
    assert np.allclose(T[:3, 2], [0, 0, 1], atol=1e-6)                     # z hacia arriba: se coge desde encima
    assert T[:3, 0] @ np.array([1.0, 0, 0]) > 0.99                         # x: del mango hacia la cabeza
    largo = 240 / 500 * z
    assert 2 * h["caja"][0] == pytest.approx(0.9 * largo, rel=0.08)        # percentiles 5-95
    assert 2 * h["caja"][1] < 0.04
    # T_cam = (T_mundo_cam)⁻¹ · T_mundo
    assert np.allclose(np.asarray(h["T_cam"]), np.linalg.inv(T_MUNDO_CAM) @ T, atol=1e-4)
    # la caja del gemelo, centrada en la herramienta (no en el mango)
    Tc = np.asarray(h["T_caja_mundo"])
    assert Tc[0, 3] == pytest.approx((320 - 320) / 500 * z, abs=0.015)


def test_sin_mango_agarre_en_el_centro():
    d = _detector([("martillo", 0.9, HERR)])
    d.paso(IMG, _escena([HERR]), K, None, ahora=10.0)
    (h,) = d.lista(ahora=10.0)
    assert not h["con_mango"] and not h["estable"]
    assert np.asarray(h["T_mundo"])[0, 3] == pytest.approx(0.0, abs=0.01)


def test_umbral_por_clase_e_ignoradas():
    mano = _rect(100, 160, 100, 180)
    d = _detector([("taladro", 0.73, mano), ("cincel", 0.95, HERR)], AUTONOMO_YOLO_CLASES_IGNORAR=("cincel",))
    d.paso(IMG, _escena([mano, HERR]), K, None, ahora=1.0)
    assert d.lista(ahora=1.0) == []                  # la mano como «taladro» a 0,73 no pasa el 0,8


def test_sin_profundidad_no_se_publica_pero_se_dibuja():
    d = _detector([("alicates", 0.9, HERR)])
    prof = np.zeros((H, W), np.uint16)
    d.paso(IMG, prof, K, None, ahora=1.0)
    assert d.lista(ahora=1.0) == []
    img = IMG.copy()
    d.dibujar(img)
    assert img.any()


def test_dos_iguales_dos_ids_y_nombres():
    a, b = _rect(100, 300, 100, 116), _rect(350, 550, 350, 366)
    d = _detector([("llave", 0.9, a), ("llave", 0.85, b)])
    prof = _escena([a, b])
    for i in range(3):
        d.paso(IMG, prof, K, None, ahora=5.0 + 0.1 * i)
    hs = d.lista(ahora=5.25)
    assert sorted(h["nombre"] for h in hs) == ["Llave 1", "Llave 2"]
    assert len({h["id"] for h in hs}) == 2 and all(h["estable"] for h in hs)


def test_seguimiento_y_olvido():
    d = _detector([("pala", 0.9, HERR)])
    prof = _escena([HERR])
    d.paso(IMG, prof, K, None, ahora=1.0)
    i0 = d.lista(ahora=1.0)[0]["id"]
    d.modelo.dets = [("pala", 0.9, np.roll(HERR, 10, axis=1))]          # se mueve 1-2 cm: la misma
    d.paso(IMG, _escena([np.roll(HERR, 10, axis=1)]), K, None, ahora=1.1)
    assert d.lista(ahora=1.1)[0]["id"] == i0
    assert d.lista(ahora=1.1 + 2.0) == []                               # sin verla 1,5 s → fuera


def test_sin_calibracion_solo_en_la_camara():
    d = _detector([("destornillador", 0.9, HERR), ("mango", 0.8, MANGO)], calibrado=False)
    d.paso(IMG, _escena([HERR]), K, None, ahora=1.0)
    (h,) = d.lista(ahora=1.0)
    assert h["T_mundo"] is None and h["T_caja_mundo"] is None
    Tc = np.asarray(h["T_cam"])
    assert Tc[2, 3] == pytest.approx(1.0 - ALTO, abs=0.003)
    assert Tc[:3, 2] @ (-Tc[:3, 3] / np.linalg.norm(Tc[:3, 3])) > 0.99  # z hacia la cámara
    assert d.caja_mundo(h["id"]) is None


def test_caja_para_el_mapa_no_quita_la_mesa():
    d = _detector([("destornillador", 0.9, HERR), ("mango", 0.8, MANGO)])
    d.paso(IMG, _escena([HERR]), K, None)
    c, semi, R = d.caja_mundo(ID_BASE)
    abajo = c[2] - semi[2]
    assert abajo > 0.005                                                 # la mesa (z = 0) sigue en el mapa
    assert c[2] + semi[2] >= ALTO + 0.015                                # y por encima, con margen
    assert np.allclose(np.asarray(R)[:, 2], [0, 0, 1])
    assert semi[0] > 0.2


def test_mangos_de_cada_uno_con_su_herramienta():
    a, b = _rect(100, 300, 100, 116), _rect(350, 550, 350, 366)
    ma, mb, suelto = _rect(100, 160, 100, 116), _rect(480, 550, 350, 366), _rect(10, 40, 400, 420)
    assert mangos_de([a, b], [mb, suelto, ma]) == {0: 2, 1: 0}


def test_puntos_mascara_quita_el_fondo():
    m = HERR.copy()
    prof = _escena([HERR])
    prof[240, 300] = 3000                                                # un píxel con la pared detrás
    P = puntos_mascara(m, prof, K, erosion_px=0)
    assert P is not None and np.all(P[:, 2] < 1.0)


def test_geometria_sin_calibracion_eje_3d():
    P = np.stack([np.linspace(-0.1, 0.1, 50), np.zeros(50), np.full(50, 0.8)], 1)
    g = geometria(P, P[:10], None)
    assert abs(g["eje"][0]) > 0.99 and g["con_mango"] is False      # 10 puntos de mango: pocos


def test_hilo_con_dar():
    d = DetectorYOLO(dict(CALIB_ROBOT_ARCHIVO="/no/existe.json", AUTONOMO_YOLO_HZ=100),
                     "/tmp", modelo=Falso([("taladro", 0.95, HERR)]))
    try:
        d.dar(IMG, K, None, _escena([HERR]))
        for _ in range(100):
            if d.lista():
                break
            time.sleep(0.02)
        assert d.lista() and d.activo and d.ms is not None
    finally:
        d.parar()


def test_sin_modelo_avisa_y_no_revienta():
    d = DetectorYOLO(dict(AUTONOMO_YOLO_MODELO="/no/existe.pt"), "/tmp", hilo=False)
    assert d._cargar() is False and "no está el modelo" in d.error and not d.activo
