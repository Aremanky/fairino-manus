"""
Calibración cámara de cabeza → robot (paso 4 de la hoja de ruta) — funciones puras.

Montaje «ojo fuera de la mano» (eye-to-hand): la cámara va fija en el cabezal del soporte y
el tablero ChArUco en la brida/mano. Como la cámara y el robot van en la MISMA peana, la
transformación cámara→robot no cambia al mover la peana: se calibra una vez y luego solo
se comprueba (calibraciones/calibrar_camara_robot.py --verificar).

Marcos (todo en metros):
  mundo    = el del MJCF (fairino_mjcf.xml), el mismo que usan el gemelo y la IK.
  brida    = marco de wrist3 ya girado (CadenaFR5.fk_marcos(q)[5]).
  cam      = cámara de color de la OAK-D (convención OpenCV: +Z adelante, +Y abajo).
  tablero  = el del ChArUco (solvePnP).
Incógnitas:  T_mundo_cam (lo que se busca)  y  T_brida_tablero (cómo quedó montado el tablero).
Para cada muestra i:  T_mundo_brida_i · T_brida_tablero  =  T_mundo_cam · T_cam_tablero_i

Montaje «ojo EN la mano» (eye-in-hand, 10-dic): la cámara A va en la brida intermedia, entre el FR5 y la mano, y el
tablero queda FIJO en la mesa. Incógnitas: T_brida_cam (dónde va la cámara en la brida) y T_mundo_tablero (dónde
quedó el tablero). Para cada muestra i:  T_mundo_brida_i · T_brida_cam · T_cam_tablero_i = T_mundo_tablero, es decir
    T_mundo_brida_i⁻¹ · T_mundo_tablero  =  T_brida_cam · T_cam_tablero_i
que es la MISMA ecuación de arriba cambiando T_mundo_brida_i por su inversa: las mismas funciones (calibrar,
descartar_peores, estimar_escala, revisar_exploracion, verificar) valen para las dos dándoles poses_robot(…,
en_mano=True). Lo que devuelven como «T_mundo_cam» es entonces T_brida_cam y como «T_brida_tablero», T_mundo_tablero.
Se guarda con guardar_muneca (calibraciones/datos/camara_muneca.json) y se lee con cargar_muneca.
"""
import datetime
import json
import math

import cv2
import numpy as np

# Métodos de cv2.calibrateHandEye (si esta versión de OpenCV lo trae) + uno propio en numpy
METODOS = {"TSAI": cv2.CALIB_HAND_EYE_TSAI, "PARK": cv2.CALIB_HAND_EYE_PARK,
           "HORAUD": cv2.CALIB_HAND_EYE_HORAUD, "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
           "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS} if hasattr(cv2, "calibrateHandEye") else {}
METODOS["AX=XB"] = None


# ── utilidades ───────────────────────────────────────────────────────────────
def inv_T(T):
    R, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def T_de(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, float).ravel()
    return T


def angulo_R(R):
    """Ángulo (grados) de una rotación."""
    return math.degrees(math.acos(float(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def proyectar_a_so3(M):
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def promediar(Ts):
    R = proyectar_a_so3(np.mean([T[:3, :3] for T in Ts], axis=0))
    return T_de(R, np.mean([T[:3, 3] for T in Ts], axis=0))


def poses_robot(cadena, qs, en_mano=False):
    """Lo que hace de «T_mundo_brida» en las cuentas para cada postura q: la pose de la brida (wrist3) en el
    mundo o, con la cámara en la mano (en_mano), su inversa (ver el principio del archivo)."""
    Ts = [cadena.fk_marcos(np.asarray(q, float))[5] for q in qs]
    return [inv_T(T) for T in Ts] if en_mano else Ts


def puntos_tablero(cuadros, lado):
    """Esquinas interiores del ChArUco en el marco del tablero (N x 3), como OpenCV."""
    nx, ny = int(cuadros[0]) - 1, int(cuadros[1]) - 1
    return np.array([[(i + 1) * lado, (j + 1) * lado, 0.0] for j in range(ny) for i in range(nx)])


def _transformar(T, P):
    return P @ T[:3, :3].T + T[:3, 3]


# ── diversidad de las posturas ───────────────────────────────────────────────
def diversidad(T_mundo_brida):
    """(giro máximo entre posturas en grados, recorrido de la brida en mm). Hacen falta giros
    variados (≥ 30-40°, en varios ejes) para que la calibración quede bien condicionada."""
    if len(T_mundo_brida) < 2:
        return 0.0, 0.0
    Rs = [T[:3, :3] for T in T_mundo_brida]
    giro = max(angulo_R(Ra.T @ Rb) for k, Ra in enumerate(Rs) for Rb in Rs[k + 1:])
    P = np.array([T[:3, 3] for T in T_mundo_brida])
    return giro, float(np.linalg.norm(P.max(0) - P.min(0)) * 1000)


# ── errores ──────────────────────────────────────────────────────────────────
def errores_mm(T_mundo_cam, T_brida_tablero, T_mundo_brida, T_cam_tablero, P_tablero):
    """Error por muestra (mm): distancia media entre las esquinas del tablero donde las ve la
    cámara y donde deberían estar según el robot y la calibración (todo en el mundo)."""
    out = []
    for Tb, Tc in zip(T_mundo_brida, T_cam_tablero):
        visto = _transformar(T_mundo_cam @ Tc, P_tablero)
        previsto = _transformar(Tb @ T_brida_tablero, P_tablero)
        out.append(float(np.mean(np.linalg.norm(visto - previsto, axis=1)) * 1000))
    return np.array(out)


# ── cálculo ──────────────────────────────────────────────────────────────────
def resolver_ax_xb(A, B):
    """X tal que A_k·X = X·B_k (Park y Martin, 1994): giro por mínimos cuadrados sobre los
    ejes de giro y traslación por mínimos cuadrados lineales."""
    M = np.zeros((3, 3))
    for Ak, Bk in zip(A, B):
        a = cv2.Rodrigues(Ak[:3, :3])[0].ravel()
        b = cv2.Rodrigues(Bk[:3, :3])[0].ravel()
        M += np.outer(b, a)
    w, V = np.linalg.eigh(M.T @ M)
    R = V @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-12))) @ V.T @ M.T
    R = proyectar_a_so3(R)
    C = np.vstack([Ak[:3, :3] - np.eye(3) for Ak in A])
    d = np.concatenate([R @ Bk[:3, 3] - Ak[:3, 3] for Ak, Bk in zip(A, B)])
    t = np.linalg.lstsq(C, d, rcond=None)[0]
    return T_de(R, t)


def _hand_eye(T_mundo_brida, T_cam_tablero, metodo):
    """T_mundo_cam por el método dado. Con cv2.calibrateHandEye en modo ojo fuera de la mano
    se le pasan las poses del robot INVERTIDAS (mundo→brida) y devuelve cam→mundo."""
    if METODOS[metodo] is None:
        # T_b_i·Y = X·T_c_i  →  (T_b_j·T_b_i⁻¹)·X = X·(T_c_j·T_c_i⁻¹)  para cada par i < j
        A, B = [], []
        n = len(T_mundo_brida)
        for i in range(n):
            for j in range(i + 1, n):
                A.append(T_mundo_brida[j] @ inv_T(T_mundo_brida[i]))
                B.append(T_cam_tablero[j] @ inv_T(T_cam_tablero[i]))
        T_mundo_cam = resolver_ax_xb(A, B)
    else:
        Tbg = [inv_T(T) for T in T_mundo_brida]
        R, t = cv2.calibrateHandEye([T[:3, :3] for T in Tbg], [T[:3, 3] for T in Tbg],
                                    [T[:3, :3] for T in T_cam_tablero], [T[:3, 3] for T in T_cam_tablero],
                                    method=METODOS[metodo])
        T_mundo_cam = T_de(R, t)
    T_brida_tablero = promediar([inv_T(Tb) @ T_mundo_cam @ Tc
                                 for Tb, Tc in zip(T_mundo_brida, T_cam_tablero)])
    return T_mundo_cam, T_brida_tablero


def _refinar(T_mundo_cam, T_brida_tablero, T_mundo_brida, T_cam_tablero, P_tablero):
    """Ajuste fino conjunto de las dos incógnitas minimizando el error 3D de las esquinas."""
    try:
        from scipy.optimize import least_squares
    except ImportError:
        return T_mundo_cam, T_brida_tablero

    def a_vec(T):
        return np.concatenate([cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3]])

    def a_T(v):
        return T_de(cv2.Rodrigues(np.asarray(v[:3], float).reshape(3, 1))[0], v[3:6])

    def residuos(x):
        Tc, Tt = a_T(x[:6]), a_T(x[6:])
        r = []
        for Tb, Tct in zip(T_mundo_brida, T_cam_tablero):
            r.append((_transformar(Tc @ Tct, P_tablero) - _transformar(Tb @ Tt, P_tablero)).ravel())
        return np.concatenate(r)

    sol = least_squares(residuos, np.concatenate([a_vec(T_mundo_cam), a_vec(T_brida_tablero)]),
                        loss="huber", f_scale=0.003)
    return a_T(sol.x[:6]), a_T(sol.x[6:])


def calibrar(T_mundo_brida, T_cam_tablero, P_tablero, refinar=True):
    """Prueba los métodos de OpenCV, se queda con el de menor error y lo refina.
    Devuelve dict con T_mundo_cam, T_brida_tablero, método, errores por muestra y resumen."""
    if len(T_mundo_brida) < 3:
        raise ValueError("Hacen falta al menos 3 muestras (mejor 15-25)")
    resultados = {}
    for nombre in METODOS:
        try:
            Tc, Tt = _hand_eye(T_mundo_brida, T_cam_tablero, nombre)
            e = errores_mm(Tc, Tt, T_mundo_brida, T_cam_tablero, P_tablero)
            if np.all(np.isfinite(e)):
                resultados[nombre] = (float(np.mean(e)), Tc, Tt)
        except (cv2.error, np.linalg.LinAlgError):
            continue
    if not resultados:
        raise RuntimeError("Ningún método de calibración dio un resultado válido")
    metodo = min(resultados, key=lambda k: resultados[k][0])
    _, Tc, Tt = resultados[metodo]
    if refinar:
        Tc2, Tt2 = _refinar(Tc, Tt, T_mundo_brida, T_cam_tablero, P_tablero)
        if np.mean(errores_mm(Tc2, Tt2, T_mundo_brida, T_cam_tablero, P_tablero)) <= resultados[metodo][0]:
            Tc, Tt, metodo = Tc2, Tt2, metodo + "+refinado"
    e = errores_mm(Tc, Tt, T_mundo_brida, T_cam_tablero, P_tablero)
    return dict(T_mundo_cam=Tc, T_brida_tablero=Tt, metodo=metodo, errores_mm=e,
                error_medio_mm=float(np.mean(e)), error_max_mm=float(np.max(e)),
                otros_metodos={k: round(v[0], 2) for k, v in resultados.items()})


def estimar_escala(T_mundo_brida, T_cam_tablero):
    """Tamaño REAL del tablero dividido por el que se le ha dado al detector (1.0 = el cuadrado
    mide lo que dice config). Sale de comparar lo que el robot mueve la brida con lo que la
    cámara ve moverse al tablero: si el cuadrado impreso es mayor que el de config, la cámara
    cree que el tablero está más cerca y que se mueve menos de lo que se mueve.

    El giro se saca como siempre (Park-Martin: no depende del tamaño) y, con él, las dos
    traslaciones y la escala s por mínimos cuadrados lineales:
        R_brida_i · t_brida_tablero − t_mundo_cam − s · R_mundo_cam · t_cam_tablero_i = −t_brida_i
    Hacen falta posturas con giros en más de un eje (las de la exploración valen de sobra)."""
    n = len(T_mundo_brida)
    if n < 4:
        raise ValueError("Hacen falta al menos 4 muestras para estimar la escala del tablero")
    A, B = [], []
    for i in range(n):
        for j in range(i + 1, n):
            A.append(T_mundo_brida[j] @ inv_T(T_mundo_brida[i]))
            B.append(T_cam_tablero[j] @ inv_T(T_cam_tablero[i]))
    R_X = resolver_ax_xb(A, B)[:3, :3]
    M = np.zeros((3 * n, 7))
    d = np.zeros(3 * n)
    for i, (Tb, Tc) in enumerate(zip(T_mundo_brida, T_cam_tablero)):
        M[3 * i:3 * i + 3, 0:3] = -np.eye(3)
        M[3 * i:3 * i + 3, 3:6] = Tb[:3, :3]
        M[3 * i:3 * i + 3, 6] = -(R_X @ Tc[:3, 3])
        d[3 * i:3 * i + 3] = -Tb[:3, 3]
    x, _, rango, sv = np.linalg.lstsq(M, d, rcond=None)
    if rango < 7 or sv[-1] < 1e-4 * sv[0]:
        raise ValueError("Las posturas no bastan para estimar la escala del tablero (giran poco o en un solo eje)")
    return float(x[6])


def revisar_exploracion(T_mundo_brida, T_cam_tablero, P_tablero, lado, tol_escala=0.03, error_max_mm=10.0):
    """Calibración aproximada con las muestras de la exploración + comprobación de que se puede
    planificar con ella. Devuelve dict(ok, problemas=[(código, texto)], aprox, escala,
    lado_estimado). Problemas:
      · "escala": el cuadrado del tablero no mide 'lado' (más de tol_escala de diferencia). Con
        el tamaño mal, la cámara y el tablero quedan situados a decenas de cm de donde están.
      · "error": las muestras no cuadran entre sí (error medio > error_max_mm): tablero que se
        mueve respecto a la mano, mal detectado, intrínsecos…"""
    aprox = calibrar(T_mundo_brida, T_cam_tablero, P_tablero)
    problemas = []
    try:
        escala = estimar_escala(T_mundo_brida, T_cam_tablero)
    except (ValueError, np.linalg.LinAlgError) as e:
        escala = float("nan")
        problemas.append(("escala", f"no se ha podido comprobar el tamaño del tablero ({e})"))
    if np.isfinite(escala) and abs(escala - 1.0) > tol_escala:
        problemas.append(("escala", f"según lo que se ha movido el robot, el cuadrado del tablero mide ≈ "
                                    f"{escala * lado * 1000:.1f} mm, y en config.py (el tablero de esta calibración) pone "
                                    f"{lado * 1000:.1f} mm"))
    if aprox["error_medio_mm"] > error_max_mm:
        problemas.append(("error", f"las muestras de la exploración no cuadran entre sí (error medio "
                                   f"{aprox['error_medio_mm']:.1f} mm, máximo admitido {error_max_mm:.0f} mm)"))
    return dict(ok=not problemas, problemas=problemas, aprox=aprox, escala=escala,
                lado_estimado=escala * lado)


def descartar_peores(T_mundo_brida, T_cam_tablero, P_tablero, max_descartes=3, umbral_mm=8.0):
    """Calibra, quita la peor muestra si pasa de umbral_mm y repite (hasta max_descartes).
    Devuelve (resultado, índices usados)."""
    idx = list(range(len(T_mundo_brida)))
    res = calibrar([T_mundo_brida[i] for i in idx], [T_cam_tablero[i] for i in idx], P_tablero)
    for _ in range(max_descartes):
        if len(idx) <= 8 or res["error_max_mm"] <= umbral_mm:
            break
        peor = idx[int(np.argmax(res["errores_mm"]))]
        idx.remove(peor)
        res = calibrar([T_mundo_brida[i] for i in idx], [T_cam_tablero[i] for i in idx], P_tablero)
    return res, idx


def verificar(calib, T_mundo_brida, T_cam_tablero, P_tablero):
    """Errores (mm) de muestras NUEVAS con una calibración guardada."""
    return errores_mm(calib["T_mundo_cam"], calib["T_brida_tablero"], T_mundo_brida, T_cam_tablero, P_tablero)


# ── vista de MuJoCo desde la cámara calibrada ────────────────────────────────
def camara_gl(T_mundo_cam, K, ancho, alto, cerca):
    """Parámetros de un mjvGLCamera que reproduce la cámara real (pinhole con su punto
    principal): pos, forward, up y el frustum en el plano cercano. OpenCV mira por +Z con +Y
    hacia abajo; OpenGL/MuJoCo usa 'up' = -Y de OpenCV."""
    R, t = T_mundo_cam[:3, :3], T_mundo_cam[:3, 3]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    return dict(pos=t.copy(), forward=R[:, 2].copy(), up=-R[:, 1].copy(),
                frustum_near=cerca, frustum_top=cerca * cy / fy, frustum_bottom=-cerca * (alto - cy) / fy,
                frustum_center=cerca * (ancho / 2.0 - cx) / fx)


# ── archivo ──────────────────────────────────────────────────────────────────
def guardar(ruta, res, *, mxid, K, dist, ancho, alto, tablero, n_muestras, usadas):
    d = dict(
        descripcion="Calibración cámara de cabeza → robot (calibraciones/calibrar_camara_robot.py). Marco 'mundo' = "
                    "el del MJCF (fairino_mjcf.xml). T_mundo_cam: punto en cámara (OpenCV) → mundo.",
        fecha=datetime.datetime.now().isoformat(timespec="seconds"), mxid=mxid,
        T_mundo_cam=np.asarray(res["T_mundo_cam"]).tolist(),
        T_brida_tablero=np.asarray(res["T_brida_tablero"]).tolist(),
        metodo=res["metodo"], error_medio_mm=round(res["error_medio_mm"], 2),
        error_max_mm=round(res["error_max_mm"], 2), otros_metodos=res.get("otros_metodos"),
        n_muestras=int(n_muestras), muestras_usadas=[int(i) for i in usadas],
        intrinsecos=dict(K=np.asarray(K).tolist(), dist=np.asarray(dist).ravel().tolist(),
                         ancho=int(ancho), alto=int(alto)),
        tablero=tablero)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2, ensure_ascii=False)
    return d


def cargar(ruta):
    with open(ruta, encoding="utf-8") as f:
        d = json.load(f)
    d["T_mundo_cam"] = np.array(d["T_mundo_cam"], float)
    d["T_brida_tablero"] = np.array(d["T_brida_tablero"], float)
    d["intrinsecos"]["K"] = np.array(d["intrinsecos"]["K"], float)
    return d


def guardar_muneca(ruta, res, *, mxid, K, dist, ancho, alto, tablero, n_muestras, usadas, extra=None):
    """Calibración de la cámara de la MUÑECA (ojo en la mano). res: lo de calibrar() con poses_robot(…, en_mano=True):
    su «T_mundo_cam» es T_brida_cam y su «T_brida_tablero», T_mundo_tablero."""
    d = dict(
        descripcion="Calibración de la cámara de la MUÑECA (ojo en la mano: calibraciones/calibrar_camara_robot.py "
                    "--camara muneca). T_brida_cam: punto en cámara (OpenCV) → marco de la brida (wrist3_Link del MJCF; "
                    "CadenaFR5.fk_marcos(q)[5]). En cada postura: T_mundo_cam = fk_marcos(q)[5] · T_brida_cam. "
                    "T_mundo_tablero: dónde estaba el tablero fijo al calibrar (solo para comprobarla).",
        montaje="muneca", fecha=datetime.datetime.now().isoformat(timespec="seconds"), mxid=mxid,
        T_brida_cam=np.asarray(res["T_mundo_cam"]).tolist(),
        T_mundo_tablero=np.asarray(res["T_brida_tablero"]).tolist(),
        metodo=res["metodo"], error_medio_mm=round(res["error_medio_mm"], 2),
        error_max_mm=round(res["error_max_mm"], 2), otros_metodos=res.get("otros_metodos"),
        n_muestras=int(n_muestras), muestras_usadas=[int(i) for i in usadas],
        intrinsecos=dict(K=np.asarray(K).tolist(), dist=np.asarray(dist).ravel().tolist(),
                         ancho=int(ancho), alto=int(alto)),
        tablero=tablero, **(extra or {}))
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2, ensure_ascii=False)
    return d


def cargar_muneca(ruta):
    """La calibración de la cámara de la muñeca con T_brida_cam y T_mundo_tablero como matrices. Para las funciones
    de arriba (verificar…), además con los nombres de la ecuación común: T_mundo_cam = T_brida_cam y
    T_brida_tablero = T_mundo_tablero."""
    with open(ruta, encoding="utf-8") as f:
        d = json.load(f)
    d["T_brida_cam"] = np.array(d["T_brida_cam"], float)
    d["T_mundo_tablero"] = np.array(d.get("T_mundo_tablero", np.eye(4)), float)
    d["intrinsecos"]["K"] = np.array(d["intrinsecos"]["K"], float)
    d["T_mundo_cam"], d["T_brida_tablero"] = d["T_brida_cam"], d["T_mundo_tablero"]
    return d


# ══════════════════════════════════════════════════════════════════════════════
# CALIBRACIÓN AUTOMÁTICA: el programa elige las posturas
# ══════════════════════════════════════════════════════════════════════════════
# 1. EXPLORAR: desde una postura en la que la cámara ya ve el tablero, movimientos pequeños
#    (sobre todo de la muñeca) → 6-10 muestras → calibración APROXIMADA.
# 2. PLANIFICAR: con esa calibración se sabe dónde aparecerá el tablero en la imagen para
#    cualquier postura. Se sortean miles de posturas cerca de la de inicio y se quedan las que
#    (a) no chocan según el modelo de colisión de la teleoperación (FR5 + mano + tablero contra
#    soporte, suelo, mesa, cámara…), (b) dejan el tablero dentro de la imagen, de cara a la
#    cámara y a buena distancia. De ellas se eligen ~20 lo más distintas posible (giros en los
#    3 ejes y posiciones repartidas) y se ordenan para que los trayectos sean cortos. Cada
#    trayecto se comprueba simulando cómo lo moverá fr5_servo; si uno choca, se pasa por la
#    postura de inicio o se descarta esa postura.
# 3. MEDIR: el robot las recorre (con el pedal) y se calcula la calibración definitiva.

GIROS_EXPLORAR_DEG = [  # (joint, grados) relativos a la postura de inicio
    (5, 15), (5, -15), (4, 12), (4, -12), (3, 10), (3, -10), (0, 6), (0, -6), (1, 5), (2, -6)]


class Colisiones:
    """Comprobador de posturas para que el robot se mueva solo. Dos capas:
      · ModeloColision (cápsulas de la teleoperación): una postura vale si no aparece NINGUNA
        colisión nueva respecto a la postura de inicio y las que ya hubiera no empeoran (el modelo
        es conservador: si la postura de inicio ya «choca» en él, es que no cuadra del todo).
      · 'mano' (choque_mano.ChoqueManoBrazo, ya con fijar_inicio): los huecos de la mano y del
        tablero con el robot, el soporte y el entorno, medidos con las piezas del gemelo. Aquí no
        se tolera nada: es lo que rompe la mano o estruja lo que sale de ella."""

    def __init__(self, modelo, q_inicio, tolerancia=0.005, mano=None):
        self.m = modelo
        self.base = {(a, b): p for a, b, p in modelo.colisiones(np.asarray(q_inicio, float))}
        self.tol = float(tolerancia)
        self.mano = mano                     # choque_mano.ChoqueManoBrazo (None = solo las cápsulas)

    def libre(self, q, margen=0.0):
        """¿Vale la postura q? margen (m): cuánto menos de lo exigido se tolera (para vigilar la
        postura REAL del robot en marcha, que va unas décimas de grado por detrás de la pedida)."""
        q = np.asarray(q, float)
        if self.mano is not None and not self.mano.ok(q, margen):
            return False
        for a, b, p in self.m.colisiones(q):
            if (a, b) not in self.base or p > self.base[(a, b)] + self.tol + margen:
                return False
        return True

    def motivo(self, q, margen=0.0):
        """Por qué NO vale la postura q (texto para el operario), o None si vale."""
        q = np.asarray(q, float)
        if self.mano is not None:
            txt = self.mano.motivo(q, margen)
            if txt:
                return txt
        for a, b, p in self.m.colisiones(q):
            if (a, b) not in self.base:
                return f"en el modelo de cápsulas, «{a}» choca con «{b}»"
            if p > self.base[(a, b)] + self.tol + margen:
                return (f"en el modelo de cápsulas, «{a}» se acerca a «{b}» "
                        f"{(p - self.base[(a, b)]) * 100:.1f} cm más que al empezar")
        return None

    def camino_libre(self, qa, qb, v_max_deg=15.0, a_max_deg=300.0, dt=0.04):
        return all(self.libre(q) for q in simular_camino(qa, qb, v_max_deg, a_max_deg, dt))

    def motivo_posturas(self, posturas, margen=0.0):
        """None si todas las posturas valen; si no, el motivo de la primera que no vale."""
        for q in posturas:
            if not self.libre(q, margen):
                return self.motivo(q, margen) or "una postura intermedia no vale"
        return None

    def motivo_camino(self, qa, qb, v_max_deg=15.0, a_max_deg=300.0, dt=0.04, margen=0.0):
        """None si todo el trayecto qa→qb (tal como lo moverá fr5_servo) vale; si no, el motivo
        de la primera postura del trayecto que no vale. margen (m): como en libre()."""
        return self.motivo_posturas(simular_camino(qa, qb, v_max_deg, a_max_deg, dt), margen)


def simular_camino(qa, qb, v_max_deg=15.0, a_max_deg=300.0, dt=0.04, max_pasos=4000):
    """Posturas intermedias (rad) del trayecto qa→qb tal como lo genera fr5_servo: cada joint
    con velocidad y aceleración limitadas por separado (no es una recta en el espacio articular)."""
    from skill_shield.hardware.fr5_servo import paso_limitado
    q = np.degrees(np.asarray(qa, float))
    obj = np.degrees(np.asarray(qb, float))
    v = np.zeros_like(q)
    out = [np.radians(q)]
    for _ in range(max_pasos):
        q, v = paso_limitado(q, v, obj, v_max_deg, a_max_deg, dt)
        out.append(np.radians(q))
        if np.max(np.abs(obj - q)) < 1e-3 and np.max(np.abs(v)) < 1e-3:
            break
    return out


def tablero_en_imagen(T_cam_tablero, K, ancho, alto, P, margen=0.08, z_min=0.25, z_max=1.6, ang_max=50.0):
    """(¿visible?, ángulo de visión en grados). Todas las esquinas dentro de la imagen con un
    margen, delante de la cámara a una distancia razonable y no demasiado de canto."""
    Pc = _transformar(T_cam_tablero, P)
    if np.any(Pc[:, 2] < z_min) or np.any(Pc[:, 2] > z_max):
        return False, 90.0
    uv = Pc[:, :2] / Pc[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    mx, my = margen * ancho, margen * alto
    if np.any(uv[:, 0] < mx) or np.any(uv[:, 0] > ancho - mx) or np.any(uv[:, 1] < my) or np.any(uv[:, 1] > alto - my):
        return False, 90.0
    n = T_cam_tablero[:3, 2]
    c = Pc.mean(0)
    ang = math.degrees(math.acos(float(np.clip(abs(n @ c) / np.linalg.norm(c), 0, 1))))
    return ang <= ang_max, ang


def tapado_por_la_mano(P_mano_brida, T_brida_cam, K, P_tablero, margen_px=12.0):
    """Para la cámara de la muñeca: f(T_cam_tablero) → True si algún punto de la mano (marco de la brida, con los dedos
    como van al calibrar) cae, visto por la cámara, encima del tablero y por delante de él. La mano va con la cámara:
    se lleva una vez a su marco."""
    Pc = _transformar(inv_T(np.asarray(T_brida_cam, float)), np.asarray(P_mano_brida, float))
    Pc = Pc[Pc[:, 2] > 0.02]                          # lo que queda delante de la cámara
    if not len(Pc):
        return lambda Tct: False
    uv_m = Pc[:, :2] / Pc[:, 2:3] * [K[0][0], K[1][1]] + [K[0][2], K[1][2]]

    def f(Tct):
        Q = _transformar(Tct, P_tablero)
        if np.any(Q[:, 2] <= 0):
            return True
        uv = Q[:, :2] / Q[:, 2:3] * [K[0][0], K[1][1]] + [K[0][2], K[1][2]]
        lo, hi = uv.min(0) - margen_px, uv.max(0) + margen_px
        dentro = np.all((uv_m >= lo) & (uv_m <= hi), axis=1) & (Pc[:, 2] < Q[:, 2].max())
        return bool(dentro.any())
    return f


def posturas_explorar(q0, colisiones, limites, v_max_deg=15.0):
    """Pequeños movimientos desde q0 (ida y vuelta) que no chocan. Devuelve lista de q."""
    out = []
    for j, g in GIROS_EXPLORAR_DEG:
        q = np.array(q0, float)
        q[j] += math.radians(g)
        if not (limites[j, 0] <= q[j] <= limites[j, 1]):
            continue
        if colisiones.libre(q) and colisiones.camino_libre(q0, q, v_max_deg):
            out.append(q)
    return out


def planificar_posturas(q0, cadena, colisiones, T_mundo_cam, T_brida_tablero, K, ancho, alto, P,
                        n=20, candidatas=4000, amplitud_deg=(30, 20, 25, 45, 45, 70), v_max_deg=15.0,
                        semilla=0, limites=None, distancia=(0.25, 1.6), en_mano=False, oculto=None):
    """Posturas para la calibración definitiva. Devuelve (lista de dicts {q, capturar}, info).
    Las de capturar=False son pasos intermedios (volver a la postura de inicio).
    limites: (6, 2) rad con el rango en el que el robot puede llegar de verdad (los límites que
    aplica fr5_servo, más estrechos que los del MJCF); None = los de la cadena.
    en_mano: la cámara va en la brida y el tablero fijo; entonces T_mundo_cam es T_brida_cam y T_brida_tablero es
    T_mundo_tablero (lo que devuelve calibrar() con poses_robot(…, en_mano=True)).
    oculto: si se da, f(T_cam_tablero) → True si algo (la propia mano) tapa el tablero: esas posturas no valen."""
    rng = np.random.default_rng(semilla)
    q0 = np.asarray(q0, float)
    lim = cadena.limites if limites is None else np.asarray(limites, float).reshape(6, 2)
    amp = np.radians(amplitud_deg)
    T_cam_mundo = inv_T(T_mundo_cam)
    buenas = []                                     # (q, T_cam_tablero)
    rechazos = dict(limites=0, imagen=0, choque=0, tapado=0)
    for _ in range(int(candidatas)):
        q = q0 + rng.uniform(-amp, amp)
        if np.any(q < lim[:, 0]) or np.any(q > lim[:, 1]):
            rechazos["limites"] += 1
            continue
        if en_mano:                                 # cámara en la brida: T_cam_tablero = (brida·X)⁻¹ · Y
            Tct = inv_T(cadena.fk_marcos(q)[5] @ T_mundo_cam) @ T_brida_tablero
        else:
            Tct = T_cam_mundo @ cadena.fk_marcos(q)[5] @ T_brida_tablero
        if not tablero_en_imagen(Tct, K, ancho, alto, P, z_min=distancia[0], z_max=distancia[1])[0]:
            rechazos["imagen"] += 1
            continue
        if oculto is not None and oculto(Tct):
            rechazos["tapado"] += 1
            continue
        if not colisiones.libre(q):
            rechazos["choque"] += 1
            continue
        buenas.append((q, Tct))
    if not buenas:
        return [], dict(rechazos=rechazos, candidatas_validas=0)

    # elegir las más distintas: muestreo del punto más lejano (giro en grados + 100·distancia en m)
    def dist(a, b):
        return angulo_R(a[1][:3, :3].T @ b[1][:3, :3]) + 100.0 * float(np.linalg.norm(a[1][:3, 3] - b[1][:3, 3]))
    elegidas = [min(range(len(buenas)), key=lambda i: float(np.linalg.norm(buenas[i][0] - q0)))]
    dmin = np.array([dist(buenas[i], buenas[elegidas[0]]) for i in range(len(buenas))])
    while len(elegidas) < min(n, len(buenas)):
        k = int(np.argmax(dmin))
        if dmin[k] <= 0:
            break
        elegidas.append(k)
        dmin = np.minimum(dmin, [dist(buenas[i], buenas[k]) for i in range(len(buenas))])

    # ordenar (vecino más cercano en joints) y comprobar cada trayecto
    pendientes = [buenas[i][0] for i in elegidas]
    plan, actual, descartadas, por_inicio = [], q0, 0, 0
    while pendientes:
        k = int(np.argmin([np.max(np.abs(q - actual)) for q in pendientes]))
        q = pendientes.pop(k)
        if colisiones.camino_libre(actual, q, v_max_deg):
            plan.append(dict(q=q.tolist(), capturar=True))
            actual = q
        elif colisiones.camino_libre(actual, q0, v_max_deg) and colisiones.camino_libre(q0, q, v_max_deg):
            plan.append(dict(q=q0.tolist(), capturar=False))
            plan.append(dict(q=q.tolist(), capturar=True))
            actual, por_inicio = q, por_inicio + 1
        else:
            descartadas += 1
    if plan and not colisiones.camino_libre(actual, q0, v_max_deg):
        pass                                        # al acabar se queda donde está (fr5 deshabilitado)
    Tb = [cadena.fk_marcos(np.array(p["q"]))[5] for p in plan if p["capturar"]]
    giro, recorrido = diversidad(Tb)
    return plan, dict(rechazos=rechazos, candidatas_validas=len(buenas), elegidas=len(Tb),
                      descartadas_por_trayecto=descartadas, pasos_por_inicio=por_inicio,
                      giro_deg=round(giro, 1), recorrido_mm=round(recorrido, 1))
