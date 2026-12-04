"""Herramientas con YOLO (skill_shield/autonomo/herramientas_yolo.py) sin cámara, sin GPU y sin ultralytics:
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
    # el agarre va en el EJE del mango: su cara de arriba (ALTO) menos el radio, que sale del ancho del mango
    r = h["radio_mango_m"]
    assert r == pytest.approx(16 / 500 * z / 2, rel=0.25)                  # 16 px de ancho (erosionado y percentiles)
    assert T[2, 3] == pytest.approx(ALTO - r, abs=0.003)
    assert not h["de_pie"] and abs(h["eje_mango"][0]) > 0.95                  # mango tumbado, a lo largo de x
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
    # el agarre en el eje del mango: su cara (a 1 − ALTO de la cámara) más el radio, a lo largo de la línea de vista
    assert Tc[2, 3] == pytest.approx(1.0 - ALTO + h["radio_mango_m"], abs=0.004)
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


# ── agarre, sentido del eje, imagen HD y el propio robot ──

def _vista(mango, prof=None):
    """geometria() de la escena de siempre (destornillador a lo largo de x), con el mango que se diga (o None)."""
    prof = _escena([HERR]) if prof is None else prof
    P = puntos_mascara(HERR, prof, K, erosion_px=0)
    Pm = None if mango is None else puntos_mascara(mango, prof, K, erosion_px=0)
    return geometria(P, Pm, T_MUNDO_CAM[:3, :3])


CABEZA = _rect(350, 440, 232, 248)            # el otro extremo (un «mango» mal detectado en la cabeza)
X_MANGO = (244.5 - 320) / 500 * (1.0 - ALTO)  # x (mundo) del centro del mango
X_CABEZA = (394.5 - 320) / 500 * (1.0 - ALTO)


def test_agarre_no_se_mezcla_cuando_el_mango_va_y_viene():
    """Antes, con el mango visto en la mitad de las imágenes, el agarre acababa entre el mango y el centro."""
    con = [("destornillador", 0.9, HERR), ("mango", 0.8, MANGO)]
    sin = [("destornillador", 0.9, HERR)]
    d = _detector(con)
    prof = _escena([HERR])
    for i in range(12):
        d.modelo.dets = con if i % 2 == 0 else sin
        d.paso(IMG, prof, K, None, ahora=100.0 + 0.1 * i)
    (h,) = d.lista(ahora=101.15)
    assert np.asarray(h["T_mundo"])[0, 3] == pytest.approx(X_MANGO, abs=0.005)
    assert np.asarray(h["T_mundo"])[:3, 0] @ np.array([1.0, 0, 0]) > 0.99
    assert h["con_mango"] and h["mango_edad_s"] is not None


def test_sin_mango_al_principio_el_eje_lo_corrige_el_mango():
    """Antes, si la primera imagen no veía el mango y el eje salía al revés, se quedaba al revés para siempre."""
    from skill_shield.autonomo.herramientas_yolo import _Pista
    g_con = _vista(MANGO)
    g_sin = _vista(None)
    g_sin["eje"] = -g_con["eje"]                         # el sentido que dé el PCA: aquí, el malo
    s = _Pista(ID_BASE, "destornillador", g_sin, 0.9, 0.0)
    assert not s.con_mango
    s.nueva(g_con, 0.9, 0.1)
    assert s.eje @ g_con["eje"] > 0.99 and s.con_mango
    assert s.agarre == pytest.approx(g_con["agarre"], abs=1e-9)    # el mango, sin mezclar con el centro
    for k in range(5):                                   # y sin el mango a la vista, el agarre se queda en él
        s.nueva(g_sin, 0.9, 0.2 + 0.1 * k)
    assert s.eje @ g_con["eje"] > 0.99
    assert np.linalg.norm(s.agarre - g_con["agarre"]) < 0.003


def test_un_mango_mal_detectado_no_mueve_nada_y_varios_giran_el_eje():
    from skill_shield.autonomo.herramientas_yolo import _Pista
    g_ok, g_malo = _vista(MANGO), _vista(CABEZA)
    assert g_ok["eje"] @ g_malo["eje"] < -0.99          # cada una dice un sentido
    s = _Pista(ID_BASE, "destornillador", g_ok, 0.9, 0.0)
    s.nueva(g_malo, 0.9, 0.1)                            # una en contra: se ignora
    assert s.eje @ g_ok["eje"] > 0.99
    assert np.linalg.norm(s.agarre - g_ok["agarre"]) < 0.003
    s.nueva(g_malo, 0.9, 0.2)                            # dos seguidas: el mango está al otro lado
    assert s.eje @ g_malo["eje"] > 0.99
    assert np.linalg.norm(s.agarre - g_malo["agarre"]) < 1e-9


def test_imagen_hd_da_lo_mismo_que_la_pequena():
    """YOLO con la HD (el doble de píxeles por lado) y la profundidad, K y el dibujo a 640x480."""
    def hd(m):
        return np.kron(m, np.ones((2, 2), bool))
    prof = _escena([HERR])
    d1 = _detector([("destornillador", 0.9, HERR), ("mango", 0.8, MANGO)])
    d2 = _detector([("destornillador", 0.9, hd(HERR)), ("mango", 0.8, hd(MANGO))])
    img_hd = np.zeros((2 * H, 2 * W, 3), np.uint8)
    for i in range(3):
        d1.paso(IMG, prof, K, None, ahora=1.0 + 0.1 * i)
        d2.paso(img_hd, prof, K, None, ahora=1.0 + 0.1 * i, tam_ref=(H, W))
    (a,), (b,) = d1.lista(ahora=1.25), d2.lista(ahora=1.25)
    assert np.allclose(np.asarray(a["T_mundo"]), np.asarray(b["T_mundo"]), atol=0.003)
    assert np.allclose(a["caja"], b["caja"], atol=0.003)
    pts = np.vstack(d2.ultimas[0]["contorno"]).reshape(-1, 2)  # el contorno, en la imagen de 640x480
    assert pts[:, 0].max() <= W and pts[:, 1].max() <= H and abs(pts[:, 0].max() - 439) <= 2
    # MIN_PX sigue siendo en píxeles de la imagen pequeña: 20x20 en la HD son 10x10 = 100 < 150
    chica = np.zeros((2 * H, 2 * W), bool)
    chica[100:120, 100:120] = True
    d3 = _detector([("llave", 0.9, chica)])
    d3.paso(img_hd, prof, K, None, ahora=1.0, tam_ref=(H, W))
    assert d3.ultimas == []


def test_lo_que_cae_sobre_el_robot_no_es_una_herramienta():
    margenes = []

    def todo_robot(P, margen):
        margenes.append(margen)
        return np.ones(len(P), bool)
    d = _detector([("taladro", 0.95, HERR)], AUTONOMO_YOLO_CONF_CLASE={})
    d.robot = todo_robot
    d.paso(IMG, _escena([HERR]), K, None, ahora=1.0)
    assert d.lista(ahora=1.0) == [] and d.n_robot == 1 and d.ultimas[0]["robot"]
    assert margenes == [pytest.approx(0.015)]
    img = IMG.copy()
    d.dibujar(img)                                       # se dibuja (en gris) para ver qué se ha quitado
    assert img.any()
    for robot in (lambda P, m: None,                                 # no se sabe dónde está el robot
                  lambda P, m: np.arange(len(P)) < 0.3 * len(P)):    # solo un trozo encima (la mano al lado)
        d = _detector([("taladro", 0.95, HERR)], AUTONOMO_YOLO_CONF_CLASE={})
        d.robot = robot
        d.paso(IMG, _escena([HERR]), K, None, ahora=1.0)
        assert len(d.lista(ahora=1.0)) == 1 and d.n_robot == 0
    d = _detector([("taladro", 0.95, HERR)], calibrado=False, AUTONOMO_YOLO_CONF_CLASE={})
    d.robot = todo_robot                                 # sin calibración no se puede saber: se publica
    d.paso(IMG, _escena([HERR]), K, None, ahora=1.0)
    assert len(d.lista(ahora=1.0)) == 1


def test_puntos_robot_del_mapa():
    """mapa.ConstructorMapa.puntos_robot: cápsulas del brazo, piezas de la mano y mallas de la última pose."""
    from skill_shield.autonomo.mapa import ConstructorMapa, MapaOcupacion
    c = ConstructorMapa.__new__(ConstructorMapa)
    c.mapa = MapaOcupacion(((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)), 0.05)
    c.robot_ult, c._arbol_robot = None, None
    P = np.array([[0.06, 0, 0.2], [0.2, 0.2, 0.2], [0.3, 0.0, 0.05], [0.61, 0, 0], [0.7, 0, 0]])
    assert c.puntos_robot(P) is None                     # sin pose real: no se sabe
    caps_r = [(np.array([0.0, 0, 0]), np.array([0.0, 0, 0.5]), 0.05)]
    caps_m = np.array([[0.3, 0, 0, 0.3, 0, 0.1, 0.02]])
    nube = np.array([[0.6, 0.0, 0.0]])
    c.robot_ult = (time.monotonic(), caps_r, caps_m, nube)
    assert c.puntos_robot(P, margen=0.015).tolist() == [True, False, True, True, False]
    c.robot_ult = (time.monotonic() - 5.0, caps_r, caps_m, nube)
    assert c.puntos_robot(P) is None                     # pose vieja: tampoco


def _cilindro(c, eje, r, largo, ojo, n=3000, seed=0):
    """Puntos de la cara de un cilindro que ve una cámara en 'ojo' (marco de la cámara = el del mundo girado)."""
    rng = np.random.default_rng(seed)
    eje = np.asarray(eje, float) / np.linalg.norm(eje)
    u = np.cross(eje, [0.0, 0.0, 1.0] if abs(eje[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    w = np.cross(eje, u)
    t = rng.uniform(-largo / 2, largo / 2, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    n_s = np.outer(np.cos(phi), u) + np.outer(np.sin(phi), w)
    P = np.asarray(c, float) + np.outer(t, eje) + r * n_s
    return P[np.sum(n_s * (np.asarray(ojo, float) - P), axis=1) > 0]     # solo la cara que mira a la cámara


def test_geometria_mango_tumbado_radio_y_agarre_en_el_eje():
    """Mango de 1,5 cm de radio tumbado en la mesa, visto desde arriba: radio ≈ 1,5 cm y el agarre en su eje
    (a 1,5 cm de la mesa), no en su cara de arriba."""
    from skill_shield.autonomo.herramientas_yolo import geometria
    r = 0.015
    Pw = _cilindro((0.0, 0.0, r), (1.0, 0.0, 0.0), r, 0.10, (0.0, 0.0, 1.0))
    Tinv = np.linalg.inv(T_MUNDO_CAM)
    Pc = Pw @ Tinv[:3, :3].T + Tinv[:3, 3]
    g = geometria(Pc, Pc, T_MUNDO_CAM[:3, :3])
    a_w = T_MUNDO_CAM[:3, :3] @ g["agarre"] + T_MUNDO_CAM[:3, 3]
    assert g["radio"] == pytest.approx(r, abs=0.002)
    assert a_w[2] == pytest.approx(r, abs=0.002) and abs(a_w[1]) < 0.002
    assert not g["de_pie"] and abs((T_MUNDO_CAM[:3, :3] @ g["eje_mango"])[0]) > 0.99


def test_geometria_mango_de_pie():
    """Mango vertical visto de lado y algo desde arriba: eje vertical (de pie) y su radio."""
    from skill_shield.autonomo.herramientas_yolo import geometria
    r = 0.012
    P = _cilindro((0.0, 0.8, -0.3), (0.0, 0.0, 1.0), r, 0.12, (0.0, 0.0, 0.0))
    g = geometria(P, P, np.eye(3))
    assert g["de_pie"] and abs(g["eje_mango"][2]) > 0.98
    assert g["radio"] == pytest.approx(r, abs=0.002)
    assert np.linalg.norm(g["agarre"][[0, 1]] - [0.0, 0.8]) < 0.004             # en el eje, no en la cara


def test_pista_clase_por_mayoria():
    """YOLO duda en una imagen (dice alicates): sigue siendo la misma herramienta y la clase la decide la mayoría."""
    dets = [("destornillador", 0.9, HERR), ("mango", 0.8, MANGO)]
    d = _detector(dets)
    prof = _escena([HERR])
    for i, c in enumerate(["destornillador", "destornillador", "alicates", "destornillador", "destornillador"]):
        dets[0] = (c, 0.9, HERR)
        d.paso(IMG, prof, K, None, ahora=1.0 + 0.1 * i)
    (h,) = d.lista(ahora=1.45)
    assert h["clase"] == "destornillador" and h["n"] == 5


def test_trio_sincronizado_color_profundidad_hd():
    """Para detectar: la imagen de color más reciente con profundidad de su mismo instante y la HD de su mismo nº."""
    from skill_shield.autonomo.camara import emparejar, trio_sincronizado
    colores = [(1.000, 10, "c10"), (1.033, 11, "c11"), (1.066, 12, "c12")]
    profs = [(0.990, "d-a"), (1.030, "d-b")]                 # la de c12 todavía no ha llegado
    hds = [(1.001, 10, "h10"), (1.034, 11, "h11")]
    assert trio_sincronizado(colores, profs, hds, 0.025) == ("c11", "d-b", "h11")
    assert trio_sincronizado(colores, [(0.5, "vieja")], hds, 0.025) is None
    assert trio_sincronizado(colores, profs, [], 0.025) == ("c11", "d-b", None)
    assert emparejar(1.0, [(None, "x"), (1.01, "y")], 0.02) == "y" and emparejar(None, [(1.0, "z")], 0.1) is None
