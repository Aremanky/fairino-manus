"""
Planificador de la tarea: lo común a herramientas y pelotas (IK, comprobaciones, mapa, cuRobo, tramos).
Las herramientas están en plan_herramienta.py, las pelotas en plan_pelota.py y la clase que las junta,
Planificador, en planificador.py. La máquina de estados de la tarea (órdenes de la web, ejecución con
el FR5) está en tarea.py.

PLAN (Planificador, en un hilo aparte: el gemelo y la web siguen funcionando mientras tanto).
IK analítica del FR5. A cada sitio se llega de frente si se puede y, si la muñeca no da, de lado
(hasta AUTONOMO_TAREA_INCLINACION_MAX_DEG); de cada sitio se guardan varias formas de llegar y se
prueban combinaciones hasta que también los tramos entre sitios están libres. Tramos RECTOS para acercar y alejar; tramos ARTICULARES para ir de un sitio
a otro (si uno choca, se prueba pasando por la postura de inicio). Cada postura del camino (cada
AUTONOMO_TAREA_PASO_DEG) se comprueba:
  · límites articulares (los que fr5_servo puede mandar, con los blandos de la controladora);
  · cápsulas del brazo contra sí mismo, el soporte, el suelo, la cámara y TELEOP_FR5_OBSTACULOS;
  · la mano, con sus mallas, contra el brazo (giro del J4 incluido), el soporte y el entorno
    (choque_mano.ChoqueManoBrazo, sin dejar que se cierre ningún hueco de la postura de inicio);
  · el mapa de obstáculos de la cámara, menos una esfera alrededor de cada marcador
    (AUTONOMO_TAREA_EXCLUIR_RADIO: el soporte o la hoja del marcador no cuentan).
RODEAR (paso 8): si el tramo directo entre dos sitios choca, y pasando por la postura de
inicio también, se busca un rodeo en el espacio de joints (RRT-Connect: dos árboles que crecen
desde cada punta con posturas al azar hasta tocarse) y se acorta con atajos rectos. Con tiempo
acotado (AUTONOMO_TAREA_RODEO_S por tramo, AUTONOMO_TAREA_RODEO_TOTAL_S por plan). La mano se
comprueba contra el mapa con los puntos de sus mallas, no con la cápsula gruesa.
Lo que NO hace todavía: personas (para eso están el pedal y la seta) ni lo desconocido del mapa.
"""
import math
import time
from collections import Counter

import numpy as np

from skill_shield.teleop_fr5.cinematica import OFFSET_PALMA_ORCA, T_de
from skill_shield.autonomo import mundo_tarea as MT

# Postura de la mano por defecto (índices de ctrl 0..16 de la mano, rad, convención del sim;
# lo no indicado = 0). Abierta = la de reposo (POSICION_STANDBY); agarre = puño de fuerza, como
# el de la demo del taladro pero con el índice cerrado igual que los demás.
MANO_ABIERTA = {0: 0.0, 13: -0.0979, 14: 0.641, 15: 0.0, 16: 0.175}
# preagarre de las herramientas: abierta, con el pulgar POR ENCIMA de la palma (con MANO_ABIERTA cuelga ~7 cm por
# debajo y no deja acercar la palma al mango). Sacada del modelo de la mano: su punto más bajo, a 3,4 cm de la palma.
MANO_PREAGARRE = {0: 0.0, 13: -0.75, 14: 0.93, 15: -0.40, 16: 0.0}
MANO_AGARRE = {0: 0.0, 2: 1.25, 3: 1.10, 5: 1.25, 6: 1.10, 8: 1.25, 9: 1.10, 11: 1.25, 12: 1.10,
               13: 0.35, 14: 0.45, 15: 0.70, 16: 0.90}
# Pelota cogida desde arriba: dedos abiertos y algo separados → rodear la pelota → apretar un poco más.
MANO_PELOTA_ABIERTA = {0: 0.0, 1: -0.20, 4: -0.10, 7: 0.0, 10: 0.15, 13: 0.0, 14: 0.9, 15: 0.0, 16: 0.0}
MANO_PELOTA_CERRADA = {0: 0.0, 1: -0.15, 2: 0.85, 3: 0.75, 4: -0.08, 5: 0.85, 6: 0.75, 7: 0.0, 8: 0.85, 9: 0.75,
                       10: 0.10, 11: 0.85, 12: 0.75, 13: 0.25, 14: 0.9, 15: 0.55, 16: 0.65}
MANO_PELOTA_APRETAR = {k: (v + 0.15 if k in (2, 3, 5, 6, 8, 9, 11, 12, 15, 16) else v)
                       for k, v in MANO_PELOTA_CERRADA.items()}
# Pinza: pulgar contra índice y medio; anular y meñique recogidos para que no estorben.
# ABIERTA: yemas a ~13 cm. CERRADA: la yema del pulgar toca la del índice (buscado con el modelo de
# la mano). Para una pelota se cierra hasta tocarla (interpolando entre las dos) y un poco más para
# apretar (AUTONOMO_TAREA_PINZA_APRIETE).
MANO_PINZA_ABIERTA = {0: 0.0, 2: 1.4, 3: 1.3, 5: 1.4, 6: 1.3, 7: 0.0, 8: 0.0, 9: 0.0, 10: 0.0, 11: 0.0, 12: 0.0,
                      13: 0.094, 14: 0.282, 15: -0.25, 16: -0.20}
MANO_PINZA_CERRADA = {0: 0.0, 2: 1.4, 3: 1.3, 5: 1.4, 6: 1.3, 7: 0.0, 8: 0.98, 9: 0.733, 10: 0.0, 11: 0.98, 12: 0.733,
                      13: 0.094, 14: 0.282, 15: 0.393, 16: 0.323}
# Destornillador virtual (marco de mano_mount): cogido como lo coge una persona, con el mango en
# el puño y la varilla saliendo por el lado del índice (+Z), punta a 9 cm de la mano.
PUNTA = (-0.03, 0.15, 0.14)
EJE = (0.0, 0.0, 1.0)
PESOS_IK = np.array([2.0, 2.0, 1.5, 1.0, 1.0, 0.5])     # qué joints «cuesta» más mover
RADIO_PUNTO_MANO = 0.012     # m: cada punto de las mallas de la mano, como bolita, al mirar qué tapa a la cámara
NOMBRES = {"base": "la base", "brazo": "el brazo", "antebrazo": "el antebrazo", "muneca": "la muñeca",
           "mano": "la mano", "suelo": "el suelo", "camara_cabeza": "la cámara de cabeza",
           "camara_a": "la cámara A (mesa)"}


class ErrorPlan(Exception):
    pass


def zona_excluida(h, T_mundo_cam, g):
    """Lo que NO cuenta como obstáculo para el sitio h (herramienta, pelota o marcador de la lista de la cámara):
    [(centro, radio)]. Marcadores: sus esquinas (AUTONOMO_TAREA_EXCLUIR_RADIO). La pelota, donde la ve la cámara
    (sin la corrección: es lo que hay en el mapa): TODOS sus cubos, que caen en una cápsula a lo
    largo del rayo de la cámara (pelotas.zona_propia, la misma que se quita del mapa), como esferas seguidas. Antes,
    r + 1 cm alrededor del centro: con el centro desviado por el estéreo, su cara salía como obstáculo («lo que
    estorba, a unos 3 cm de la pelota, de unos 8 cm de alto») y no había forma de bajar a cogerla."""
    from skill_shield.autonomo.pelotas import esferas_capsula, params_zona, zona_propia
    c = np.asarray(h["T_mundo"], float)[:3, 3]
    if h.get("tipo") != "pelota":
        return [(c, float(_g(g, "AUTONOMO_TAREA_EXCLUIR_RADIO", 0.09)))]
    r = float(h.get("diametro_m") or 0.07) / 2
    a, b, radio = zona_propia(c, r, T_mundo_cam, margen=float(_g(g, "AUTONOMO_TAREA_EXCLUIR_PELOTA_MARGEN", 0.0)),
                              **params_zona(g))
    return esferas_capsula(a, b, radio)


def _puntos_caja(T, semi, paso=0.015):
    """Puntos de la superficie de una caja (centro y ejes T, semilados semi), cada ~paso, en el mundo."""
    semi = np.asarray(semi, float)
    ejes = [np.linspace(-v, v, max(2, int(math.ceil(2.0 * v / paso)) + 1)) for v in semi]
    caras = []
    for k in range(3):
        i, j = [m for m in range(3) if m != k]
        A, B = np.meshgrid(ejes[i], ejes[j], indexing="ij")
        for s_ in (-1.0, 1.0):
            P = np.zeros((A.size, 3))
            P[:, i], P[:, j], P[:, k] = A.ravel(), B.ravel(), s_ * semi[k]
            caras.append(P)
    P = np.unique(np.round(np.vstack(caras), 6), axis=0)
    T = np.asarray(T, float)
    return P @ T[:3, :3].T + T[:3, 3]


def _rot_eje(eje, ang):
    x, y, z = _unit(eje)
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def _alinear(a, b):
    """Giro mínimo que lleva el vector unitario a sobre b."""
    a, b = _unit(a), _unit(b)
    v, c = np.cross(a, b), float(a @ b)
    if c > 1 - 1e-12:
        return np.eye(3)
    if c < -1 + 1e-12:
        u, _ = _base_perp(a)
        return _rot_eje(u, math.pi)
    return _rot_eje(v, math.atan2(np.linalg.norm(v), c))


def _tipo_razon(m):
    """Agrupa los motivos para el mensaje («J5 se sale…» → la muñeca no se dobla tanto)."""
    if m.startswith(("J4", "J5", "J6")):
        return "la muñeca tendría que doblarse más de lo que permiten sus límites (J4-J6)"
    if m.startswith(("J1", "J2", "J3")):
        return "el brazo tendría que salirse de sus límites (J1-J3)"
    if "bajaría de la mesa" in m or "la mano tocaría la mesa" in m:
        return "la mano bajaría más que la pelota (se metería en la mesa)"
    if "tocaría la mesa" in m:
        return ("la pelota que lleva se metería en la mesa" if m.startswith("la pelota")
                else "la herramienta que lleva se metería en la mesa" if m.startswith("la herramienta")
                else "el brazo tocaría la mesa")
    if "mapa" in m or "apoyo" in m:
        return ("la herramienta que lleva tocaría la mesa u otro obstáculo que ve la cámara"
                if m.startswith("la herramienta") else
                "la mano tocaría la mesa u otro obstáculo que ve la cámara" if m.startswith(("la mano", "la pelota"))
                else "el brazo tocaría un obstáculo que ve la cámara")
    if m.startswith("la mano queda"):
        return "la mano queda demasiado cerca del propio brazo o del soporte"
    if m.startswith("la herramienta que lleva queda"):
        return "la herramienta que lleva queda demasiado cerca del propio brazo o del soporte"
    return "chocaría (" + m.split(" (")[0] + ")"


def _cronometrado(nombre):
    """Suma a self.tiempos[nombre] lo que tarda el método (solo la llamada más externa si se anida)."""
    import functools

    def deco(f):
        @functools.wraps(f)
        def envuelto(self, *a, **k):
            prof = self.__dict__.setdefault("_crono_prof", Counter())
            prof[nombre] += 1
            t = time.perf_counter()
            try:
                return f(self, *a, **k)
            finally:
                prof[nombre] -= 1
                if prof[nombre] == 0:
                    self.__dict__.setdefault("tiempos", Counter())[nombre] += time.perf_counter() - t
        return envuelto
    return deco


def _dist_poligono(poli, x):
    """Distancia (m) del punto x (2D) al borde del polígono poli (N x 2)."""
    poli, x = np.asarray(poli, float), np.asarray(x, float)
    b = np.roll(poli, -1, axis=0)
    e = b - poli
    t = np.clip(np.einsum("ij,ij->i", x - poli, e) / np.maximum(np.einsum("ij,ij->i", e, e), 1e-12), 0.0, 1.0)
    return float(np.min(np.linalg.norm(poli + t[:, None] * e - x, axis=1)))


def _envolvente_convexa(P):
    """Polígono convexo (vértices en orden) que envuelve los puntos P (N x 2)."""
    from scipy.spatial import ConvexHull
    P = np.asarray(P, float)
    return P[ConvexHull(P).vertices]


def _unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _base_perp(z):
    """Dos vectores unitarios perpendiculares a z (y entre sí)."""
    z = _unit(z)
    a = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = _unit(np.cross(a, z))
    return u, np.cross(z, u)


def _g(cfg, clave, defecto):
    v = cfg.get(clave)
    return defecto if v is None else v


# ══════════════════════════════════════════════════════════════════════════════
# PLAN
# ══════════════════════════════════════════════════════════════════════════════

class Fase:
    """Un tramo del plan: brazo (qs, posturas seguidas, N x 6) o mano (postura de destino)."""

    def __init__(self, nombre, qs=None, mano=None, dur=None, comprobar=None):
        self.nombre = nombre
        self.qs = None if qs is None else np.asarray(qs, float).reshape(-1, 6)
        self.mano = mano
        self.dur = dur
        self.comprobar = comprobar          # p. ej. "agarre": la Tarea mira los táctiles al empezarla
        self.mano_chk = (None, None)        # (postura de la mano, carga) con la que se comprobó el tramo

    def __repr__(self):
        que = (f"mano {self.mano}" if self.mano else f"{len(self.qs)} posturas" if self.qs is not None
               else f"comprobar {self.comprobar}")
        return f"Fase({self.nombre!r}, {que})"


class Plan:
    def __init__(self, q0, fases, nombre="coger, usar y dejar"):
        self.q0 = np.asarray(q0, float)
        self.fases = list(fases)
        self.nombre = nombre
        self.pelota = None                  # (pelotas) lo necesario para afinar la bajada al ejecutar
        self.posturas = {}                  # posturas de la mano propias de este plan (la pinza)

    @property
    def q_final(self):
        for f in reversed(self.fases):
            if f.qs is not None:
                return f.qs[-1]
        return self.q0


_AVISO_CUROBO = None


class PlanificadorBase:
    """cadena: CadenaFR5 · cfg: dict con las claves de config · T_mundo_cam: calibración (para
    meter la cámara de cabeza como obstáculo). modelo / choque: para las pruebas."""

    def __init__(self, cadena, cfg, T_mundo_cam=None, modelo=None, choque=None):
        from skill_shield.autonomo.mapa import modelo_colision
        from skill_shield.hardware.fr5_servo import PARAMETROS_POR_DEFECTO, limites_envio_rad
        self.c = cadena
        g = dict(cfg)
        self.modelo = modelo or modelo_colision(cadena, g, T_mundo_cam)
        # huecos de la mano FIJOS para la tarea (choque_mano.desde_config_tarea); con
        # AUTONOMO_TAREA_HUECOS_DESDE_INICIO = True, las reglas de la calibración (hueco que no se cierra
        # respecto a la postura de inicio), como antes
        self.huecos_desde_inicio = bool(_g(g, "AUTONOMO_TAREA_HUECOS_DESDE_INICIO", False))
        if choque is None:
            from skill_shield.autonomo.choque_mano import desde_config, desde_config_tarea
            choque = (desde_config(cadena, g, entorno=self.modelo.entorno) if self.huecos_desde_inicio
                      else desde_config_tarea(cadena, g, entorno=self.modelo.entorno))
        self.choque = choque
        p = dict(PARAMETROS_POR_DEFECTO)
        p.update({k: g[k] for k in p if g.get(k) is not None})
        from skill_shield.hardware.fr5_servo import limites_autonomo_deg
        lim = limites_envio_rad(p, g.get("FR5_LIMITES_BLANDOS_DEG"))
        # las HERRAMIENTAS (y volver al inicio desde donde las deja), con los del modo autónomo (AUTONOMO_FR5_LIMITES_DEG:
        # J4-J6 sin los «humanos» de la teleoperación), con los que fr5_servo recorta en este modo (modo.py). La pelota
        # y lo demás siguen con los de la teleoperación (con la muñeca libre sus planes cambian y no están probados)
        lim_herr = limites_envio_rad(p, limites_autonomo_deg(g))
        # posturas que NUNCA (FR5_ZONAS_PROHIBIDAS_DEG, grados de la controladora: q_FR5 = SIGNO·grados(q) + OFFSET)
        self._zonas = list(g.get("FR5_ZONAS_PROHIBIDAS_DEG") or [])
        self._signo_fr5 = np.asarray(p["FR5_SIGNO"], float)
        self._offset_fr5 = np.asarray(p["FR5_OFFSET_DEG"], float)
        m = math.radians(float(_g(g, "AUTONOMO_TAREA_MARGEN_LIMITES_DEG", 2.0)))
        self.lo = np.maximum(lim[:, 0], cadena.limites[:, 0]) + m
        self.hi = np.minimum(lim[:, 1], cadena.limites[:, 1]) - m
        self._lim_herr = (np.maximum(lim_herr[:, 0], cadena.limites[:, 0]) + m,
                          np.minimum(lim_herr[:, 1], cadena.limites[:, 1]) - m)
        self.paso = math.radians(float(_g(g, "AUTONOMO_TAREA_PASO_DEG", 2.0)))
        self.d_agarre = float(_g(g, "AUTONOMO_TAREA_DIST_AGARRE", 0.10))
        self.d_previa = float(_g(g, "AUTONOMO_TAREA_DIST_PREVIA", 0.14))   # = config.py
        self.punta = np.asarray(_g(g, "AUTONOMO_TAREA_PUNTA", PUNTA), float)
        self.eje = _unit(_g(g, "AUTONOMO_TAREA_EJE", EJE))       # hacia dónde apunta el destornillador
        self.uso_previa = float(_g(g, "AUTONOMO_TAREA_USO_PREVIA", 0.12))
        self.uso_cerca = float(_g(g, "AUTONOMO_TAREA_USO_CERCA", 0.02))
        self.uso_lejos = float(_g(g, "AUTONOMO_TAREA_USO_LEJOS", 0.06))
        self.uso_giro = math.radians(float(_g(g, "AUTONOMO_TAREA_USO_GIRO_DEG", 30.0)))
        self.uso_veces = int(_g(g, "AUTONOMO_TAREA_USO_VECES", 3))
        self.n_vueltas = int(_g(g, "AUTONOMO_TAREA_VUELTAS_PROBADAS", 12))
        self.margen_mapa = float(_g(g, "AUTONOMO_TAREA_MARGEN_MAPA", 0.03))
        self.salto_max = math.radians(8.0)        # entre dos posturas seguidas de un tramo recto
        self.inc_max = float(_g(g, "AUTONOMO_TAREA_INCLINACION_MAX_DEG", 60.0))
        self.inc_paso = float(_g(g, "AUTONOMO_TAREA_INCLINACION_PASO_DEG", 20.0))
        self.n_azimut = int(_g(g, "AUTONOMO_TAREA_DIRECCIONES", 8))
        self.inclinaciones = []                   # inclinación usada en cada sitio del último plan
        self.n_opciones = int(_g(g, "AUTONOMO_TAREA_OPCIONES", 3))     # formas de llegar a cada sitio
        self.n_opciones_gpu = int(_g(g, "AUTONOMO_TAREA_OPCIONES_GPU", 8))   # con cuRobo (goalset), más
        self.n_probar = 8                          # candidatas que se prueban por inclinación
        self._arbol, self._res = None, 0.02
        # la mano contra el mapa: con los puntos de sus mallas (marco de wrist3), no con su cápsula
        P = getattr(self.choque, "mano", None)
        self._ruta_xml = g.get("RUTA_XML")
        if P is None:
            self._mano_pts0 = None
        else:                                     # (los últimos n_mano_muneca, la brida y la cámara de la muñeca)
            P = np.asarray(P, float)
            n_c = int(getattr(self.choque, "n_mano_muneca", 0) or 0)
            self._mano_pts0 = self._reducir_mano(P[:len(P) - n_c], P[len(P) - n_c:])
        self._mano_pts = self._mano_pts0          # la que se usa ahora (cambia con la postura de la fase)
        self._carga = None                         # puntos de lo que lleva la mano (marco de wrist3)
        self._que_carga = "la pelota que lleva"    # cómo se llama en los motivos (o «la herramienta que lleva»)
        self._posturas = {k: _postura_cfg(g, c, d) for k, c, d in (
            ("pelota_abierta", "AUTONOMO_TAREA_MANO_PELOTA_ABIERTA", MANO_PELOTA_ABIERTA),
            ("pelota_cerrada", "AUTONOMO_TAREA_MANO_PELOTA_CERRADA", MANO_PELOTA_CERRADA))}
        self._nubes = {}
        self._nubes_dedos = {}                    # clave → máscara de los puntos de _nube_postura que son de los dedos
        self._mano_dedos, self._holgura_dedos = None, None      # los de un tramo (con_mano(..., holgura_dedos=))
        self._C = np.zeros((0, 3))                # vóxeles ocupados (ya sin lo excluido)
        self._arbol_suave = None                  # (ya no se usa: ver zonas_apoyo)
        self._C_quitado = np.zeros((0, 3))        # vóxeles quitados por «excluir» (la pelota y lo de debajo)
        self._suelo = None                        # (árbol 2D de las columnas quitadas, z mínima de cada una)
        self._choques = []                        # vóxeles del mapa con los que ha chocado la mano (para explicarlo)
        self.margen_suave = float(_g(g, "AUTONOMO_TAREA_MARGEN_APOYO", 0.005))
        # las cápsulas del brazo ya son más gordas que el brazo de verdad: con el mapa basta menos margen
        self.margen_mapa_brazo = float(_g(g, "AUTONOMO_TAREA_MARGEN_MAPA_BRAZO", 0.015))
        # rodear obstáculos (paso 8)
        self.rodeo = bool(_g(g, "AUTONOMO_TAREA_RODEAR", True))
        self.rodeo_s = float(_g(g, "AUTONOMO_TAREA_RODEO_S", 6.0))           # por tramo
        self.rodeo_total_s = float(_g(g, "AUTONOMO_TAREA_RODEO_TOTAL_S", 25.0))  # por plan
        self._rodeo_resto = self.rodeo_total_s
        self._permitir_rodeo = False
        self.rodeos = 0                                                          # cuántos tramos rodean
        self._rng = np.random.default_rng(int(_g(g, "AUTONOMO_TAREA_SEMILLA", 0)))
        # pelotas
        self.pel_holgura = float(_g(g, "AUTONOMO_TAREA_PELOTA_HOLGURA_PALMA", 0.03))
        self.pel_subida = float(_g(g, "AUTONOMO_TAREA_PELOTA_SUBIDA", 0.12))
        # la pelota objetivo es un obstáculo para cuRobo mientras se va hacia ella (el brazo la rodea); la
        # bajada final (recta propia) la sigue ignorando y, ya cogida, va en las esferas de la mano
        self.obj_curobo = bool(_g(g, "AUTONOMO_CUROBO_PELOTA_OBSTACULO", True))
        self.obj_curobo_tramos = tuple(_g(g, "AUTONOMO_CUROBO_PELOTA_OBSTACULO_TRAMOS", ("ir a la pelota",)) or ())
        self._objetivo_curobo = None                       # dict(c, r) de la pelota del plan en curso
        self.zona_apoyo = float(_g(g, "AUTONOMO_TAREA_PELOTA_ZONA_APOYO", 0.20))   # + radio, en horizontal
        self.apoyo_grueso = float(_g(g, "AUTONOMO_TAREA_PELOTA_APOYO_GRUESO", 0.06))  # capa de mesa con ruido
        self.grosor_suelo = float(_g(g, "AUTONOMO_TAREA_PELOTA_GROSOR_SUELO", 0.08))  # grosor de ese «suelo»
        # donde está apoyada la pelota, el suelo cubre TODA la zona (no solo donde la cámara vio la
        # mesa: la tapa la propia mano, la pelota o el halo) y vale también para el BRAZO, hasta esta profundidad
        self.grosor_suelo_zona = float(_g(g, "AUTONOMO_TAREA_PELOTA_GROSOR_SUELO_ZONA", 0.30))
        # TODA la mano (el pulgar también) a esta distancia como mínimo por encima de la mesa: la
        # altura de la pelota, la calibración y la mano real frente a su malla tienen 1-2 cm de error, y con
        # 5 mm el pulgar de la pinza (que coge la pelota por debajo de su centro) tocaba la mesa
        self.holgura_mesa_mano = float(_g(g, "AUTONOMO_TAREA_HOLGURA_MESA_MANO", 0.02))
        self.holgura_dejada_de_pie = float(_g(g, "AUTONOMO_TAREA_HOLGURA_DEJADA_DE_PIE", 0.0))
        self._holgura_mano = None          # la de un tramo concreto (con_mano(..., holgura_mesa=)); None: la de arriba
        # comprobación CONTINUA entre dos posturas seguidas de un tramo (mano, lo que lleva y brazo):
        # si lo que se mueve un punto puede ser más que su holgura al mapa, se mira también entre medias
        self.continuo = bool(_g(g, "AUTONOMO_TAREA_CONTINUO", True))
        self.subdiv_max = int(_g(g, "AUTONOMO_TAREA_SUBDIV_MAX", 4))          # 2° / 2⁴ = 0,125° como mucho
        # lo que la cámara NO ha visto cuenta como coste: de dos caminos válidos, el que menos pasa
        # por ahí (no se prohíbe: no sabemos qué hay, pero mejor no meter la mano)
        self.peso_desconocido = float(_g(g, "AUTONOMO_TAREA_PESO_DESCONOCIDO", 2.0))
        self.alternativas = int(_g(g, "AUTONOMO_TAREA_ALTERNATIVAS", 1))      # planes completos que se comparan (1 = el primero)
        self.alternativas_gpu = int(_g(g, "AUTONOMO_TAREA_ALTERNATIVAS_GPU", 4))  # lo mismo, con cuRobo
        self._visto = None
        # comprobación del mapa EN LOTE con un mapa de distancias (GPU si hay; comprobador_lote.py)
        from skill_shield.autonomo.comprobador_lote import crear_motor
        self.comprobar_lote = bool(_g(g, "AUTONOMO_TAREA_COMPROBAR_LOTE", True))
        self._lote_torch, self._lote_dev = crear_motor(str(_g(g, "AUTONOMO_TAREA_COMPROBAR_MOTOR", "auto")))
        self._md, self._md_arbol, self._libre_cache, self._libre_ctx = None, None, {}, None
        self.lote_aciertos = self.lote_dudas = 0
        self.lote_tam = max(1, int(_g(g, "AUTONOMO_TAREA_COMPROBAR_LOTE_TAM", 24)))
        # cuRobo (GPU): propone los tramos articulares; los de aquí los verifican.
        # se crea al FINAL de __init__ (necesita la pinza para meter la pelota cogida en sus esferas)
        self.curobo, self.tramos_curobo, self.curobo_rechazos = None, 0, 0
        # fallos de la GPU: ya no la apagan para toda la sesión; se avisa y se reintenta en el siguiente plan
        self._curobo_pausado, self.curobo_fallos = None, 0
        self._lote_pausado, self.lote_fallos = None, 0
        self.gpu_fallos_max = int(_g(g, "AUTONOMO_TAREA_GPU_FALLOS_MAX", 3))
        # cuRobo que no SIRVE (no falla, pero no resuelve ningún tramo): tras curobo_fallos_max_plan intentos
        # sin ningún tramo bueno, el resto del plan va sin él; tras curobo_inutiles_max planes así, se apaga
        self.curobo_fallos_max_plan = int(_g(g, "AUTONOMO_CUROBO_FALLOS_MAX_PLAN", 3))
        self.curobo_inutiles_max = int(_g(g, "AUTONOMO_CUROBO_PLANES_INUTILES_MAX", 2))
        self.curobo_intentos = self.curobo_fallos_plan = self.planes_curobo_inutiles = 0
        self._curobo_inutil, self._plan_empezado = False, False
        self.tiempos = Counter()
        self.avisos = []                          # avisos del último plan (se enseñan en la web)
        self.rrt_con_curobo = bool(_g(g, "AUTONOMO_TAREA_RRT_CON_CUROBO", False))
        self._discos = []                         # [(centro xy, radio, z del suelo, grosor, envolvente, r pelota)]
        self._mesa = None                         # (z, vértices xy) de la mesa medida con un plano
        self._superficies = []                    # mesas del mapa [(z, vértices xy)]
        self._zonas_actuales = ()
        self.zona_extra = float(_g(g, "AUTONOMO_TAREA_PELOTA_ZONA_MESA_EXTRA", 0.15))   # dónde se busca la mesa
        # quitado el relleno de columnas hasta el suelo bajo cada cubo (AUTONOMO_TAREA_MAPA_MACIZO,
        # ya apagado desde el 17-nov): los cubos del mapa son solo lo que mide la cámara. Las MESAS detectadas como
        # plano siguen siendo losas (AUTONOMO_TAREA_MESA_HASTA_SUELO: hasta dónde llega su fondo)
        self.mesa_hasta_suelo = bool(_g(g, "AUTONOMO_TAREA_MESA_HASTA_SUELO", True))
        self.grupo_min = int(_g(g, "AUTONOMO_TAREA_MAPA_GRUPO_MIN", 12))   # grupos de cubos más pequeños: ruido
        ent = getattr(self.modelo, "entorno", None)
        self.z_suelo_mapa = getattr(ent, "z_suelo", None)
        if self.z_suelo_mapa is None:
            self.z_suelo_mapa = g.get("SOPORTE_SUELO_Z")
        # ir de un sitio a otro POR ARRIBA: subir en vertical hasta pasar por encima de lo que
        # haya en el camino, trasladarse a esa altura y bajar en vertical (como se hace en pick-and-place)
        self.por_alto = bool(_g(g, "AUTONOMO_TAREA_POR_ALTO", True))
        self.alto_margen = float(_g(g, "AUTONOMO_TAREA_ALTO_MARGEN", 0.10))    # m sobre lo más alto del pasillo
        self.alto_max = float(_g(g, "AUTONOMO_TAREA_ALTO_MAX", 0.35))          # m que puede subir sobre el sitio más alto
        self.alto_pasillo = float(_g(g, "AUTONOMO_TAREA_ALTO_PASILLO", 0.15))  # m de ancho extra del pasillo
        self.tramos_por_alto = 0
        self.apoyo_tol = float(_g(g, "AUTONOMO_TAREA_PELOTA_APOYO_TOL", 0.04))  # m que puede corregir la mesa medida
        # si el brazo le tapa a la cámara la zona del objetivo, primero se aparta para mirar
        self.mirar_radio = float(_g(g, "AUTONOMO_TAREA_MIRAR_RADIO", 0.15))    # m alrededor del objetivo que hay que ver
        self.mirar_s = float(_g(g, "AUTONOMO_TAREA_MIRAR_S", 2.0))             # s quieto mirando antes de replanificar
        pm = _g(g, "AUTONOMO_TAREA_POSTURA_MIRAR_DEG", None)                  # postura fija para mirar (o None: busca)
        self.postura_mirar = None if pm is None else np.radians(np.asarray(pm, float))
        self.pel_inc_max = float(_g(g, "AUTONOMO_TAREA_PELOTA_INCLINACION_MAX_DEG", 90.0))  # 90 = de lado
        self.pel_dedos = float(_g(g, "AUTONOMO_TAREA_PELOTA_DEDOS_EXTRA", 0.035))     # 0 = sin «con los dedos»
        self.margen_propio = float(_g(g, "AUTONOMO_TAREA_MARGEN_PROPIO", 0.05))     # cubos pegados al robot: él
        self.margen_mapa_malla = float(_g(g, "AUTONOMO_TAREA_MARGEN_MAPA_MALLA", 0.02))
        # puntos de las mallas del brazo (marco de su eslabón), para mirarlo contra el mapa
        self._brazo_pts = []
        arboles = getattr(self.choque, "arboles", None) or {}
        if arboles:
            from skill_shield.autonomo.choque_mano import reducir
            nombres = {"upperarm_Link": "el brazo", "forearm_Link": "el antebrazo", "wrist1_Link": "la muñeca"}
            self._brazo_pts = [(marco, reducir(np.asarray(a.data), 0.02), nombres[k])
                               for k, (marco, a) in arboles.items() if k in nombres]
        self.quitados_propios = 0
        self.afinar_s = float(_g(g, "AUTONOMO_TAREA_PELOTA_AFINAR_S", 2.0))   # 0 = sin parar a afinar
        self.pref_derecho = float(_g(g, "AUTONOMO_TAREA_PELOTA_PREFERIR_DERECHO", 0.3))  # coste por rad de inclinación
        # formas de coger la pelota, en orden de preferencia (primero en pinza)
        self.pel_modos = tuple(_g(g, "AUTONOMO_TAREA_PELOTA_MODOS", ("pinza",)))
        # la pinza, desde ARRIBA y con pulgar e índice a los lados de la pelota (no por debajo)
        self.pinza_arriba = bool(_g(g, "AUTONOMO_TAREA_PINZA_DESDE_ARRIBA", True))
        self.pinza_inc_max = float(_g(g, "AUTONOMO_TAREA_PINZA_INCLINACION_MAX_DEG", 20.0))
        self.pinza_ab = _postura_cfg(g, "AUTONOMO_TAREA_MANO_PINZA_ABIERTA", MANO_PINZA_ABIERTA)
        self.pinza_ce = _postura_cfg(g, "AUTONOMO_TAREA_MANO_PINZA_CERRADA", MANO_PINZA_CERRADA)
        ap = _g(g, "AUTONOMO_TAREA_PINZA_APRIETE", (0.15, 0.30))   # cuánto más se cierra tras tocarla (0..1)
        self.pinza_apriete = (float(ap[0]), float(ap[1]))
        # punto de pinza MEDIDO en la mano real (marco de la brida; calibraciones/medir_punto_pinza.py) o None
        pm = _g(g, "AUTONOMO_TAREA_PINZA_PUNTO_BRIDA_M", None)
        self.pinza_punto_brida = None if pm is None else np.asarray(pm, float).reshape(3)
        self.lejos_hombro = float(_g(g, "AUTONOMO_TAREA_LEJOS_HOMBRO", 1.0))
        self.alcance_palma = float(_g(g, "AUTONOMO_TAREA_ALCANCE_PALMA_M", 1.14))   # máx. hombro → centro de la palma
        self.lejos_camara = float(_g(g, "AUTONOMO_TAREA_LEJOS_CAMARA", 1.0))
        self.k_ruido = float(_g(g, "AUTONOMO_TAREA_RUIDO_PROF_K", 0.02))     # m de ruido por m² de distancia
        self.T_cam = None if T_mundo_cam is None else np.asarray(T_mundo_cam, float)
        self.T_cam_afinar = None                   # la cámara A, si es con la que se afinará (Tarea la pone)
        self.dejar_de_pie = False
        self.modo_pelota = None                   # cómo se cogió la pelota en el último plan
        # escena FIJA (escena_fija.py): mesas, cajonera… escaneadas una vez y guardadas como cajas.
        # Su superficie entra como cubos limpios (el mapa en vivo ya no los pone) y sus tapas como «suelo»
        # para mano y brazo; siguen ahí aunque la mano o el brazo las tapen a la cámara
        from skill_shield.autonomo.escena_fija import EscenaFija
        self.escena = EscenaFija(g)
        self._fijo_version, self._fijo_pts, self._tapas_fijas = None, np.zeros((0, 3)), []
        self._superficies_vivas = []
        self.apoyo_fijo_tol = float(_g(g, "AUTONOMO_ESCENA_FIJA_APOYO_TOL", 0.05))
        self.apoyo_fijo_margen = float(_g(g, "AUTONOMO_ESCENA_FIJA_APOYO_MARGEN_XY", 0.05))
        # pelota medida con OTRA cámara (la A, cerca y bien calibrada) más baja que la tapa sobre la que está
        # (escaneada con la de cabeza): manda la altura de la pelota y esa tapa se baja en este plan
        self.altura_otra_camara = bool(_g(g, "AUTONOMO_TAREA_PELOTA_ALTURA_CAMARA_A", True))
        # ninguna mesa puede atravesar la pelota apoyada (la «mesa doble» de dos cámaras): _tapas_que_atraviesan
        self.mesa_no_atraviesa = bool(_g(g, "AUTONOMO_TAREA_MESA_NO_ATRAVIESA", True))
        self.mesa_atraviesa_max = float(_g(g, "AUTONOMO_TAREA_MESA_ATRAVIESA_MAX_M", 0.05))
        self._avisos_apoyo = []                   # avisos de apoyar(): _empezar los pasa a self.avisos
        self._tapas_bajadas = []                  # [(xy de la pelota, radio, z de la tapa, z nueva o None)]
        self._z_fijo_usado = None
        # MUNDO SIMPLE (mundo_tarea.py): mesas = losas (escena fija, planos del mapa, mesa medida),
        # el resto = cubos del mapa sin la capa de la mesa, y tres márgenes. "completo" = como antes.
        self.mundo_simple = str(_g(g, "AUTONOMO_TAREA_MUNDO", "simple")).lower() == "simple"
        self._losas = []
        self.holgura_mesa_brazo = float(_g(g, "AUTONOMO_TAREA_HOLGURA_MESA_BRAZO", 0.02))
        self.quitados_mesa = 0
        if self.mundo_simple:
            mb = float(_g(g, "AUTONOMO_TAREA_MARGEN_BRAZO", 0.02))
            self.margen_mapa_brazo = self.margen_mapa_malla = mb
        # la pelota se coloca deslizándola por el RAYO de la cámara hasta apoyarla en la mesa
        self.pelota_por_rayo = bool(_g(g, "AUTONOMO_TAREA_PELOTA_POR_RAYO", True))
        self._T_cam_medida = None                  # cámara→mundo con la que se midió la pelota (o T_cam)
        # al elegir la postura de encima de la pelota, que el brazo NO le tape la pelota a la cámara
        # (ahí se para a afinar): coste por la parte tapada y, por encima de TAPADA_MAX, al final de la lista
        self.peso_tapada = float(_g(g, "AUTONOMO_TAREA_PESO_TAPADA", 2.0))
        self.tapada_max = float(_g(g, "AUTONOMO_TAREA_TAPADA_MAX_PLAN", 0.25))
        self._mirar_obj = None                     # (centro, radio) del objeto que hay que ver al afinar
        # pinza: si la punta de los dedos baja por debajo del punto de pinza más de lo que deja la
        # holgura con la mesa, se coge la pelota algo por encima de su centro (hasta esta fracción del radio)
        self.pinza_elevar_max = float(_g(g, "AUTONOMO_TAREA_PINZA_ELEVAR_MAX_FRAC", 0.35))
        self.lote_ik = max(16, int(_g(g, "AUTONOMO_TAREA_LOTE_IK", 512)))
        # tramos rectos a velocidad CARTESIANA de la palma (m/s), más despacio en la llegada
        self.vel_cart = float(_g(g, "AUTONOMO_TAREA_VEL_CART_M_S", 0.05))
        self.lento_m = float(_g(g, "AUTONOMO_TAREA_LLEGADA_LENTA_M", 0.03))
        self.vel_lenta = float(_g(g, "AUTONOMO_TAREA_VEL_LLEGADA_M_S", 0.02))
        # cierre de la mano con los TÁCTILES (cada dedo hasta que toca) y bajada vigilada
        self.cierre_tactil = bool(_g(g, "AUTONOMO_TAREA_CIERRE_TACTIL", True))
        self.cierre_n = float(_g(g, "AUTONOMO_TAREA_CIERRE_TACTIL_N", 0.2))
        self.cierre_s = float(_g(g, "AUTONOMO_TAREA_CIERRE_TACTIL_S", 2.5))
        # herramientas de forma CONOCIDA (YOLO o catálogo de marcadores): ver _planificar_herramienta
        self.herr_cruzar = bool(_g(g, "AUTONOMO_TAREA_HERRAMIENTA_CRUZAR", True))
        self.herr_giro_max = math.radians(float(_g(g, "AUTONOMO_TAREA_HERRAMIENTA_GIRO_MAX_DEG", 20.0)))
        # si así no sale ninguna, otra pasada más en diagonal hasta esto (0 = no)
        self.herr_giro_reserva = math.radians(float(_g(g, "AUTONOMO_TAREA_HERRAMIENTA_GIRO_RESERVA_DEG", 40.0) or 0.0))
        self.herr_holgura = float(_g(g, "AUTONOMO_TAREA_HERRAMIENTA_HOLGURA", 0.02))
        dp = _g(g, "AUTONOMO_TAREA_HERRAMIENTA_DIST_PALMA", None)
        self.herr_dist_palma = None if dp is None else float(dp)
        self.herr_apriete = float(_g(g, "AUTONOMO_TAREA_HERRAMIENTA_APRIETE", 0.10))
        self.herr_paso = 0.015                     # m entre los puntos de la caja de la herramienta cogida
        # agarre de verdad: preagarre (pulgar por encima de la palma) y la palma a radio + cara + holgura del mango
        self.herr_agarre_real = bool(_g(g, "AUTONOMO_TAREA_HERRAMIENTA_AGARRE_REAL", True))
        self.palma_cara = float(_g(g, "AUTONOMO_TAREA_PALMA_CARA_M", 0.022))
        self.herr_holgura_palma = float(_g(g, "AUTONOMO_TAREA_HERRAMIENTA_HOLGURA_PALMA", 0.015))
        # con la palma a 1-2 cm del mango, el pulgar del preagarre y el borde de la palma quedan a ~radio + 0,8 cm de
        # la mesa: con los 2 cm de HOLGURA_MESA_MANO (los de la pelota) no salía ninguna herramienta tumbada
        self.herr_holgura_mesa_mano = float(_g(g, "AUTONOMO_TAREA_HERRAMIENTA_HOLGURA_MESA_MANO", 0.01))
        # al cogerla, los DEDOS pueden rozar el apoyo y meterse hasta esto (lo estimado tiene ruido; están hechos
        # para tocar): solo los dedos, no la palma ni el antebrazo de la mano
        self.herr_dedos_en_apoyo = float(_g(g, "AUTONOMO_TAREA_HERRAMIENTA_DEDOS_EN_APOYO_M", 0.005))
        self.herr_de_lado = bool(_g(g, "AUTONOMO_TAREA_HERRAMIENTA_DE_LADO", True))
        self.herr_de_lado_inc = float(_g(g, "AUTONOMO_TAREA_HERRAMIENTA_DE_LADO_INC_MAX_DEG", 20.0))
        self.herr_levantar = float(_g(g, "AUTONOMO_TAREA_PROBAR_AGARRE_SUBIR_M", 0.10))
        # quieto antes y después de cogerla, para que el FR5 mida la carga (0 sin carga dinámica)
        self.carga_quieto_s = float(_g(g, "AUTONOMO_TAREA_CARGA_QUIETO_S", 1.2)) \
            if bool(_g(g, "AUTONOMO_FR5_CARGA_DINAMICA", True)) else 0.0
        self._posturas["agarre"] = _postura_cfg(g, "AUTONOMO_TAREA_MANO_AGARRE", MANO_AGARRE)
        self._posturas["preagarre"] = _postura_cfg(g, "AUTONOMO_TAREA_MANO_PREAGARRE", MANO_PREAGARRE)
        self._cargar_fijo()
        if str(_g(g, "AUTONOMO_TAREA_PLANIFICADOR", "propio")).lower() == "curobo":
            self.curobo = self._crear_curobo(g)

    def _con_malla(self, cap):
        """¿Ese eslabón ya se mira con los puntos de sus MALLAS (self._brazo_pts: brazo, antebrazo y giro del
        J4)? Entonces su cápsula, más gorda, no se mira además contra el mapa ni las mesas. Con las cápsulas ajustadas
        a las mallas, la del giro del J4 es la «muñeca» del marco 3; las de wrist2 y wrist3 siguen."""
        if not self._brazo_pts:
            return False
        if cap.nombre in ("brazo", "antebrazo"):
            return True
        return cap.nombre == "muneca" and getattr(cap, "k", None) == 3 and any(m == 3 for m, _, _ in self._brazo_pts)

    def _cargar_fijo(self):
        """Recarga la escena fija si ha cambiado (otro escaneo, o el archivo editado a mano)."""
        self.escena.actualizar()
        if self._fijo_version == (self.escena.version, self._res):
            return
        self._fijo_version = (self.escena.version, self._res)
        from skill_shield.autonomo.escena_fija import superficie
        # mundo simple: las cajas fijas son LOSAS (sus tapas, macizas hacia abajo), no cubos
        P = np.zeros((0, 3)) if self.mundo_simple else superficie(self.escena.cajas, self._res)
        V = np.asarray(self.escena.voxeles, float).reshape(-1, 3)
        self._fijo_pts = np.vstack([P, V]) if len(V) else P
        self._tapas_fijas = [(float(z), np.asarray(p, float)) for z, p in self.escena.tapas()]

    def _apoyo_fijo(self, p, r):
        """Altura de la tapa FIJA sobre la que está apoyada una pelota (centro p, radio r), o None.
        El escaneo suele sacar la tapa MÁS PEQUEÑA que la de verdad (la pelota y su alrededor se quitan, y
        los bordes se ven mal): una pelota sobre la caja blanca quedaba 1-2 cm fuera de la tapa escaneada, no se
        apoyaba en ella y se usaba la mesa medida en vivo (3 cm más baja: un plano entre la caja y la cajonera). La
        pelota quedaba «metida» en la tapa y ninguna bajada servía («la mano tocaría la mesa»). Ahora vale también
        si la pelota (o su punto deslizado por el rayo de la cámara hasta esa altura) está a menos de
        AUTONOMO_ESCENA_FIJA_APOYO_MARGEN_XY del borde de la tapa. Primero las tapas que la tienen dentro."""
        from skill_shield.autonomo.tsdf import dentro_poligono
        p = np.asarray(p, float)
        dentro, cerca = [], []
        for z, poli in self._tapas_fijas:
            dz = z + r - p[2]
            if abs(dz) > self.apoyo_fijo_tol:
                continue
            q = self.por_rayo(p, z + r)
            pts = np.array([p[:2]] + ([q[:2]] if q is not None else []), float)
            if dentro_poligono(poli, pts).any():
                dentro.append((abs(dz), z))
            elif min(_dist_poligono(poli, x) for x in pts) <= self.apoyo_fijo_margen:
                cerca.append((abs(dz), z))
        for lista in (dentro, cerca):
            if lista:
                return min(lista)[1]
        return None

    # ── mapa ──
    def poner_mapa(self, centros, res, excluir=()):
        """centros: vóxeles ocupados (N x 3). excluir: [(centro, radio)] que no cuentan."""
        C = self._sin_grupos_sueltos(np.asarray(centros if centros is not None else [], float).reshape(-1, 3),
                                     float(res or 0.02))
        self._res = float(res or 0.02)
        self._cargar_fijo()                       # + la escena fija, con su forma limpia
        if len(self._fijo_pts):
            C = np.vstack([C, self._fijo_pts])
        self._superficies = list(self._superficies_vivas) + list(self._tapas_fijas)
        quitado = []
        for c, r in excluir:
            dentro = np.linalg.norm(C - np.asarray(c, float), axis=1) <= float(r)
            quitado.append(C[dentro])
            C = C[~dentro]
        self._C = C
        self._C_quitado = np.vstack(quitado) if quitado else np.zeros((0, 3))
        self._res = float(res or 0.02)
        self._mesa = None                         # la mesa medida (z, envolvente): la pone el plan
        # las tapas bajadas son de UN plan de la pelota (apoyar): antes se quedaban para el siguiente (también
        # en uno de herramienta, que no llama a apoyar)
        self._tapas_bajadas, self._avisos_apoyo = [], []
        self.zonas_apoyo(())
        return len(C)

    def _sin_grupos_sueltos(self, C, res):
        """Quita los grupos de cubos (vecinos en 26 direcciones) de menos de grupo_min cubos: ruido
        del estéreo flotando. Lo que está apoyado en algo (en la mesa, en una caja) va unido a su grupo."""
        if self.grupo_min <= 1 or len(C) < 2:
            return C
        from scipy.ndimage import label
        idx = np.round((C - C.min(0)) / res).astype(int)
        g = np.zeros(tuple(idx.max(0) + 1), bool)
        g[tuple(idx.T)] = True
        etq, _ = label(g, structure=np.ones((3, 3, 3), bool))
        e = etq[tuple(idx.T)]
        tam = np.bincount(e)
        return C[tam[e] >= self.grupo_min]

    def _superficies_ajustadas(self):
        """self._superficies con la tapa sobre la que está la pelota (apoyar) AMPLIADA hasta debajo de la
        pelota (el escaneo la saca más pequeña) y, si la pelota la midió la cámara A más baja, BAJADA a su altura
        (si no, la mano «se mete» en una tapa que la cámara de cabeza ve 2-3 cm más alta). Las mesas vivas del mapa
        que estén entre las dos alturas, encima de la pelota, también se bajan."""
        if not self._tapas_bajadas:
            return list(self._superficies)
        from skill_shield.autonomo.tsdf import dentro_poligono
        out = []
        for z, poli in self._superficies:
            poli = np.asarray(poli, float)
            for xy, rb, z_tapa, z_nueva in self._tapas_bajadas:
                dentro = dentro_poligono(poli, xy[None, :])[0]
                if not dentro and _dist_poligono(poli, xy) > self.apoyo_fijo_margen:
                    continue
                if abs(z - z_tapa) < 1e-6:                 # la tapa en la que se apoya: hasta debajo de la pelota
                    if not dentro:
                        poli = _envolvente_convexa(np.vstack([poli, xy + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * rb]))
                    if z_nueva is not None:
                        z = z_nueva
                elif z_nueva is not None and z_nueva < z <= z_tapa + 0.005:
                    z = z_nueva
            out.append((z, poli))
        return out

    def zonas_apoyo(self, zonas):
        """Con el mundo simple: mesas = losas y, de los cubos del mapa, fuera la capa de la mesa.
        Solo las zonas (pelota o dejada) que NO están apoyadas en ninguna losa conocida se tratan como
        antes (_zonas_apoyo_completo). Con AUTONOMO_TAREA_MUNDO = "completo", todo como antes."""
        if not self.mundo_simple:
            self._losas = []
            return self._zonas_apoyo_completo(zonas)
        losas = MT.losas_de(self._superficies_ajustadas() + ([self._mesa] if self._mesa is not None else []),
                            lambda z: z - self._grosor_mesa(z))
        sueltas = []
        for zona in zonas:
            c, rb = np.asarray(zona[0], float), float(zona[2])
            if MT.losa_bajo(losas, c - [0.0, 0.0, rb], self.apoyo_tol) is None:
                sueltas.append(zona)              # no se sabe en qué está apoyada: como antes
        self._zonas_apoyo_completo(sueltas, con_superficies=False)
        self._zonas_actuales = tuple(zonas)
        self._losas = losas
        self.quitados_mesa = 0
        if losas and self._arbol is not None:
            from scipy.spatial import cKDTree
            C = self._arbol.data
            # la capa: lo que la cámara ve de la propia mesa sale hasta 1 cubo + el ruido del estéreo por encima
            capa = (self._res + self.k_ruido * np.sum((C - self.T_cam[:3, 3]) ** 2, axis=1)
                    if self.T_cam is not None else 2 * self._res)
            # una tapa bajada en este plan (_tapas_bajadas): su capa se quita también a la altura a la que la VE
            # la cámara; si no, sus cubos se quedaban flotando encima de la tapa bajada
            orig = (MT.losas_de(self._superficies, lambda z: z - self._grosor_mesa(z)) if self._tapas_bajadas else [])
            C2, self.quitados_mesa = MT.quitar_capa_mesa(C, losas + orig, capa, self._res)
            if self.quitados_mesa:
                self._arbol = cKDTree(C2) if len(C2) else None

    def _zonas_apoyo_completo(self, zonas, con_superficies=True):
        """zonas: [(centro de la pelota, radio horizontal, radio de la pelota)]. Es el sitio por el que
        TIENE que pasar la mano para cogerla (o dejarla): alrededor de la pelota y por debajo de
        su parte de arriba. Ahí solo puede haber la pelota y la mesa en la que está, y es justo
        donde la profundidad tiene más ruido (bordes de la pelota, mesa vista en ángulo y de
        lejos: sale como una capa de 4-6 cm de grueso). Así que ahí los vóxeles NO cuentan y, en
        su lugar, nada de la mano (ni la pelota que lleva) puede bajar de la parte de abajo de la
        pelota (+ AUTONOMO_TAREA_MARGEN_APOYO): un suelo plano donde está la mesa de verdad.
        Lo que haya más alto que la pelota (una caja al lado, una bolsa…) sigue contando, y lo
        que esté muy por debajo también (AUTONOMO_TAREA_PELOTA_APOYO_GRUESO + el ruido): si la
        pelota está en alto (en una caja, en la mano de alguien), la mesa de abajo y el brazo de
        quien la sujeta son obstáculos de verdad y no ponen «suelo» a la altura de la pelota."""
        from scipy.spatial import cKDTree
        C, Q = self._C, self._C_quitado
        fuera = np.zeros(len(C), bool)
        suelo_C, suelo_Q = np.full(len(C), np.inf), np.full(len(Q), np.inf)
        # zona «entera» (la pelota apoyada en algo, o la dejada tumbada): el suelo cubre todo el
        # disco y vale para mano Y brazo hasta grosor_suelo_zona. Si no (la dejada de pie, en una hoja: la
        # pelota se suelta en el aire), como antes: solo donde la cámara vio algo y solo para la mano.
        self._discos = []
        normales = []
        for zona in zonas:
            c, rh, rb = zona[:3]
            entera = bool(zona[3]) if len(zona) > 3 else True
            c = np.asarray(c, float)
            # hasta un vóxel por encima de la pelota (su parte de arriba cae en el vóxel de encima) +
            # el ruido de la profundidad a esa distancia (crece con la distancia al cuadrado)
            techo = c[2] + float(rb) + self._res + self.ruido_prof(c)
            fondo = c[2] - float(rb) - self.apoyo_grueso - self._res - self.ruido_prof(c)
            z_min = float(c[2] - rb + self.margen_suave)
            if entera:
                # la mesa es la ENVOLVENTE (en planta) de lo que la cámara ve a la altura de la pelota
                # alrededor de ella, buscando algo más lejos que la zona: así se tapa el hueco que deja la
                # mano (o lo olvidado) pero no se inventa mesa más allá de su borde
                lejos = float(rh) + self.zona_extra
                en_m = ((np.linalg.norm(C[:, :2] - c[:2], axis=1) < lejos) & (C[:, 2] < techo) & (C[:, 2] > fondo))
                en_q = (np.linalg.norm(Q[:, :2] - c[:2], axis=1) < lejos) & (Q[:, 2] > fondo) & (Q[:, 2] < techo)
                self._discos.append((c[:2].copy(), float(rh), z_min, self.grosor_suelo_zona,
                                     _envolvente(np.vstack([C[en_m, :2], Q[en_q, :2]]), self._res),
                                     float(rb) + self._res))
            else:
                normales.append((c, rh, rb))
            en = ((np.linalg.norm(C[:, :2] - c[:2], axis=1) < float(rh)) & (C[:, 2] < techo)
                  & (C[:, 2] > fondo))
            fuera |= en
            if entera:
                continue                                      # su suelo es el disco entero
            suelo_C[en] = np.minimum(suelo_C[en], z_min)      # si se solapan, el suelo más bajo
            enq = (np.linalg.norm(Q[:, :2] - c[:2], axis=1) < float(rh)) & (Q[:, 2] > fondo)
            suelo_Q[enq] = np.minimum(suelo_Q[enq], z_min)
        self._zonas_actuales = tuple(zonas)
        self._version_mundo = getattr(self, "_version_mundo", 0) + 1
        for z_m, poli in (self._superficies if con_superficies else ()):   # mesas del mapa
            env = _envolvente(poli, 0.0)
            if env is not None:
                self._discos.append((poli.mean(0), np.inf, float(z_m) + self.margen_suave,
                                     self._grosor_mesa(z_m), env, 0.0))
        if self._mesa is not None and con_superficies:
            # la mesa MEDIDA (plano de la profundidad alrededor del objeto, pelotas.py): es suelo en
            # toda su envolvente, para mano y brazo, aunque no haya cubos (tapada, olvidada, hueco del mapa)
            z_m, poli = self._mesa
            env = _envolvente(np.asarray(poli, float), 0.0)
            if env is not None:
                self._discos.append((np.asarray(poli, float).mean(0), np.inf, float(z_m) + self.margen_suave,
                                     self._grosor_mesa(z_m), env, 0.0))
        self._arbol = cKDTree(C[~fuera]) if (~fuera).any() else None
        # el suelo solo está donde la cámara vio algo (la mesa, o la pelota apoyada en ella):
        # donde no hay nada no se inventa una mesa
        # y siempre, justo debajo de cada pelota (lo que ocupa), lo que la sostiene: aunque la cámara no
        # lo vea (la tapa la propia pelota, o se quitó su halo del mapa), los dedos no pasan por debajo
        D = []
        for c, _rh, rb in normales:
            c = np.asarray(c, float)
            g_ = np.arange(-float(rb), float(rb) + 1e-9, 0.5 * self._res)
            X, Y = np.meshgrid(g_, g_)
            k = X ** 2 + Y ** 2 <= float(rb) ** 2
            D.append(np.column_stack([X[k] + c[0], Y[k] + c[1], np.full(k.sum(), c[2] - rb + self.margen_suave)]))
        D = np.vstack(D) if D else np.zeros((0, 3))
        con_suelo = fuera & np.isfinite(suelo_C)
        S = np.vstack([C[con_suelo], Q[np.isfinite(suelo_Q)], np.column_stack([D[:, :2], np.zeros(len(D))])])
        z = np.r_[suelo_C[con_suelo], suelo_Q[np.isfinite(suelo_Q)], D[:, 2]]
        self._suelo = (cKDTree(S[:, :2]), z) if len(S) else None
        self._arbol_suave = None

    def _grosor_mesa(self, z_m):
        """Una mesa detectada como plano es maciza hasta el suelo (una cajonera, un mueble); si no, la capa
        de siempre."""
        if self.mesa_hasta_suelo and self.z_suelo_mapa is not None:
            return max(float(z_m) - float(self.z_suelo_mapa), self.grosor_suelo_zona)
        return self.grosor_suelo_zona

    # ── comprobación del mapa en lote ──
    def _mapa_dist(self):
        if not self.comprobar_lote or self._arbol is None or self._arbol_suave is not None:
            return None
        if self._md_arbol is not self._arbol:            # (se guarda el árbol mismo, no su id: los id se reusan)
            from skill_shield.autonomo.comprobador_lote import MapaDistancias
            self._md = MapaDistancias(self._arbol.data, self._res)
            self._md_arbol = self._arbol
        self._ctx_lote()
        return self._md

    def _ctx_lote(self):
        ctx = (self._arbol, self._mano_pts, self._carga, getattr(self.choque, "exigido", None))
        if self._libre_ctx is None or any(a is not b for a, b in zip(ctx, self._libre_ctx)):
            self._libre_cache, self._libre_ctx = {}, ctx  # otro mapa, otra mano, carga o inicio: se olvida

    def _choque_lote(self):
        return self.comprobar_lote and hasattr(self.choque, "cumple_lote")

    def _puntos_lote(self, Qs, marcos_lista=None):
        """(N, M, 3) puntos del robot (lo mismo que mira motivo() contra el mapa) y (M,) sus umbrales."""
        h = 0.5 * self._res
        grupos, U = [], []
        ms = marcos_lista if marcos_lista is not None else [self.c.fk_marcos(q) for q in Qs]
        R5 = np.stack([m[5][:3, :3] for m in ms])
        t5 = np.stack([m[5][:3, 3] for m in ms])
        for pts, u in ((self._mano_pts, self.margen_mapa + h), (self._carga, self.margen_mapa + h)):
            if pts is not None and len(pts):
                grupos.append(np.matmul(R5, pts.T).transpose(0, 2, 1) + t5[:, None, :])
                U.append(np.full(len(pts), u))
        for marco, pts, _ in self._brazo_pts:
            R = np.stack([m[marco][:3, :3] for m in ms])
            t = np.stack([m[marco][:3, 3] for m in ms])
            grupos.append(np.matmul(R, pts.T).transpose(0, 2, 1) + t[:, None, :])
            U.append(np.full(len(pts), self.margen_mapa_malla + h))
        caps = [self.modelo.capsulas(q, m) for q, m in zip(Qs, ms)]
        for k, c0 in enumerate(caps[0]):
            if c0.nombre == "base" or (c0.nombre == "mano" and self._mano_pts is not None) or self._con_malla(c0):
                continue
            n = max(2, int(math.ceil(np.linalg.norm(c0.b - c0.a) / 0.02)) + 1)
            s_ = np.linspace(0.0, 1.0, n)
            A = np.stack([cs[k].a for cs in caps])
            B = np.stack([cs[k].b for cs in caps])
            grupos.append(A[:, None, :] + s_[None, :, None] * (B - A)[:, None, :])
            U.append(np.full(n, c0.r + self.margen_mapa_brazo + h))
        return np.concatenate(grupos, axis=1), np.concatenate(U)

    @staticmethod
    def _clave_libre(q):
        return np.asarray(q, float).tobytes()

    def prefiltrar(self, Qs):
        """Mira de una vez (mapa de distancias en la GPU si hay + árbol solo para lo que queda cerca) qué
        posturas de Qs chocan con el mapa y cuáles con la mano contra el brazo. Resultado EXACTO (el mismo
        que postura a postura): motivo() lo usa y solo repite la cuenta en las que chocan, para el texto."""
        Qs = np.asarray(Qs, float).reshape(-1, 6)
        md = self._mapa_dist()
        ch = self._choque_lote()
        if not len(Qs) or (md is None and not ch):
            return
        self._ctx_lote()
        from skill_shield.autonomo.comprobador_lote import exacto_en_lote
        ms = [self.c.fk_marcos(q) for q in Qs]
        def calcular(torch, dev):
            lm = lc = None
            if md is not None:
                P, U = self._puntos_lote(Qs, ms)
                lm = exacto_en_lote(md, self._arbol, P, U, torch, dev)
            if ch:
                lc = self.choque.cumple_lote(ms, torch=torch, dev=dev)
            return lm, lc
        try:
            lm, lc = calcular(self._lote_torch, self._lote_dev)
        except Exception as e:                           # la GPU nunca debe tumbar el plan
            if self._lote_torch is None:
                raise
            self.lote_fallos += 1
            self._lote_pausado = (self._lote_torch, self._lote_dev)
            self._lote_torch = self._lote_dev = None
            txt = f"la comprobación en la GPU falló ({e}): este plan va con numpy"
            print(f"⚠️  Tarea: {txt} (fallo {self.lote_fallos}/{self.gpu_fallos_max}).")
            self.avisos.append(txt)
            lm, lc = calcular(None, None)
        if len(self._libre_cache) > 200000:
            self._libre_cache = {}
        for k, q in enumerate(Qs):
            self._libre_cache[self._clave_libre(q)] = (None if lm is None else bool(lm[k]),
                                                       None if lc is None else bool(lc[k]))

    def motivos(self, qs):
        """motivo() de cada postura de qs, en orden, comprobándolas EN LOTES (de lote_tam): para en
        cuanto una choca, así no se gasta en las de detrás (un tramo que choca suele hacerlo pronto)."""
        qs = np.asarray(qs, float).reshape(-1, 6)
        for k0 in range(0, len(qs), self.lote_tam):
            trozo = qs[k0:k0 + self.lote_tam]
            self.prefiltrar(trozo)
            for q in trozo:
                yield q, self.motivo(q)

    def _de_cache(self, q, cual):
        r = self._libre_cache.get(self._clave_libre(q))
        return None if r is None else r[cual]

    def _contar(self, r):
        if r:
            self.lote_aciertos += 1
        else:
            self.lote_dudas += 1
        return r

    def _mapa_libre(self, q, marcos=None):
        md = self._mapa_dist()
        if md is None:
            return False
        r = self._de_cache(q, 0)
        if r is None:
            from skill_shield.autonomo.comprobador_lote import exacto_en_lote
            P, U = self._puntos_lote(np.asarray(q, float)[None], None if marcos is None else [marcos])
            r = bool(exacto_en_lote(md, self._arbol, P, U)[0])   # una sola: numpy (la GPU no compensa)
        return self._contar(r)

    def _choque_libre(self, q, marcos):
        if not self._choque_lote():
            return False
        self._ctx_lote()
        r = self._de_cache(q, 1)
        if r is None:                                    # no estaba en un lote: la cuenta exacta, rápida
            r = self.choque.ok_rapido(marcos)
        return self._contar(r)

    def _bajo_suelo(self, P, solo_discos=False):
        """¿Algún punto de P (mundo) por debajo del «suelo» de las zonas de apoyo?"""
        return bool(self._mascara_suelo(P, solo_discos).any())

    def _mascara_suelo(self, P, solo_discos=False):
        """Máscara de los puntos de P (mundo) que quedan por debajo del «suelo» (dentro de su capa)."""
        P = np.asarray(P, float)
        out = np.zeros(len(P), bool)
        if self._discos:
            fl, gr = np.full(len(P), np.inf), np.zeros(len(P))
            for cxy, rh, zs, g, env, rb in self._discos:
                d = np.linalg.norm(P[:, :2] - cxy, axis=1)
                en = (d < rh) & (zs < fl)                       # si se solapan, el más bajo
                if en.any():
                    sobre_mesa = d[en] < rb                     # justo debajo de la pelota, siempre
                    if env is not None:
                        sobre_mesa |= env.find_simplex(P[en, :2]) >= 0
                    en[np.nonzero(en)[0][~sobre_mesa]] = False
                fl[en], gr[en] = zs, g
            en = np.isfinite(fl)
            out[en] |= (P[en, 2] < fl[en]) & (P[en, 2] > fl[en] - gr[en])
        if self._suelo is not None and not solo_discos:
            arbol2d, z_suelo = self._suelo
            d, i = arbol2d.query(P[:, :2], distance_upper_bound=self._res)
            sobre = np.isfinite(d)
            # el «suelo» es una capa (la mesa o lo que sostiene la pelota), no infinito hacia
            # abajo: muy por debajo (al llevar la pelota a una dejada más baja) no cuenta
            if sobre.any():
                zs = z_suelo[i[sobre]]
                out[sobre] |= (P[sobre, 2] < zs) & (P[sobre, 2] > zs - self.grosor_suelo)
        return out

    def ruido_prof(self, p):
        """Ruido (m) de la profundidad estéreo en el punto p: k · distancia² a la cámara."""
        if self.T_cam is None:
            return 0.0
        d = float(np.linalg.norm(np.asarray(p, float) - self.T_cam[:3, 3]))
        return self.k_ruido * d * d

    def _nube_postura(self, clave):
        """Puntos de la mano (marco de wrist3) con los dedos en la postura «clave» (None = a 0)."""
        if clave is None or self._ruta_xml is None or self._mano_pts0 is None:
            return self._mano_pts0
        if clave not in self._nubes:
            from skill_shield.autonomo.choque_mano import PIEZAS_MUNECA, nube_mano
            post = tuple(sorted(self._posturas[clave].items()))
            self._nubes[clave] = self._reducir_mano(
                nube_mano(self._ruta_xml, post, solo=lambda n: n not in PIEZAS_MUNECA),
                nube_mano(self._ruta_xml, post, solo=lambda n: n in PIEZAS_MUNECA))
        return self._nubes[clave]

    @staticmethod
    def _reducir_mano(H, C=None, n=400):
        """~n puntos de la mano H, cogidos como siempre (uno de cada len/n), y los de la brida intermedia, el soporte y
        la cámara de la muñeca (C) detrás, con el MISMO paso: la mano lleva los mismos puntos que antes de la cámara
        (10-dic) y la cámara, los suyos con la misma densidad."""
        H = np.asarray(H, float)
        paso = max(1, len(H) // n)
        if C is None or not len(C):
            return H[::paso]
        return np.vstack([H[::paso], np.asarray(C, float)[::paso]])

    def _dedos_postura(self, clave):
        """Máscara de los puntos de _nube_postura(clave) que son de los DEDOS (falanges y yemas)."""
        if clave not in self._nubes_dedos:
            P = np.asarray(self._nube_postura(clave), float)
            from scipy.spatial import cKDTree
            from skill_shield.autonomo.choque_mano import es_dedo, nube_mano
            D = nube_mano(self._ruta_xml, () if clave is None else tuple(sorted(self._posturas[clave].items())),
                          solo=es_dedo) if self._ruta_xml else np.zeros((0, 3))
            self._nubes_dedos[clave] = (cKDTree(D).query(P)[0] < 0.004) if len(D) and len(P) else np.zeros(len(P), bool)
        return self._nubes_dedos[clave]

    def _mascara_camara(self, P):
        """Máscara de los puntos P (marco de wrist3, los de la mano) que son de la brida intermedia, el soporte o la
        cámara de la muñeca (no se mueven con los dedos); None si el gemelo no los tiene."""
        if not hasattr(self, "_cam_arbol"):
            self._cam_arbol, self._cam_mascaras = None, {}
            if self._ruta_xml:
                try:
                    from scipy.spatial import cKDTree
                    from skill_shield.autonomo.choque_mano import PIEZAS_MUNECA, nube_mano
                    C = nube_mano(self._ruta_xml, (), 0.004, 0, solo=lambda n: n in PIEZAS_MUNECA)
                    self._cam_arbol = cKDTree(C) if len(C) else None
                except Exception:
                    self._cam_arbol = None
        if self._cam_arbol is None or not len(P):
            return None
        e = self._cam_mascaras.get(id(P))
        if e is None or e[0] is not P:                   # (se guarda el array: su id no se reutiliza)
            e = (P, self._cam_arbol.query(P, distance_upper_bound=0.005)[0] < 0.005)
            if len(self._cam_mascaras) < 64:
                self._cam_mascaras[id(P)] = e
        return e[1]

    def con_mano(self, clave=None, carga=None, choque=False, holgura_mesa=None, holgura_dedos=None):
        """Contexto: comprobar las posturas con la mano en la postura «clave» y llevando «carga»
        (puntos en el marco de wrist3, p. ej. la pelota cogida). choque=True: la carga se mira además contra
        el brazo, el soporte y el entorno, como la mano (una herramienta larga puede dar con el antebrazo).
        holgura_mesa: la de la mano con la mesa en este tramo (None: holgura_mesa_mano; negativa: puede tocarla,
        como lo que lleva apoyado). holgura_dedos: la de los DEDOS en este tramo, si es otra (al coger una herramienta
        apoyada pueden rozar el apoyo: están hechos para eso)."""
        pl = self
        poner = getattr(pl.choque, "poner_carga", None)

        class _Ctx:
            def __enter__(self):
                self.antes = (pl._mano_pts, pl._carga, getattr(pl.choque, "carga", None), pl._que_carga,
                              pl._holgura_mano, pl._mano_dedos, pl._holgura_dedos)
                pl._mano_pts, pl._carga = pl._nube_postura(clave), carga
                pl._que_carga = "la herramienta que lleva" if choque else "la pelota que lleva"
                pl._holgura_mano = None if holgura_mesa is None else float(holgura_mesa)
                pl._holgura_dedos = None if holgura_dedos is None else float(holgura_dedos)
                pl._mano_dedos = None if holgura_dedos is None else pl._dedos_postura(clave)
                if poner is not None:
                    poner(carga if choque else None, pl.herr_holgura)
                return pl

            def __exit__(self, *a):
                pl._mano_pts, pl._carga, c, pl._que_carga, pl._holgura_mano, pl._mano_dedos, pl._holgura_dedos = self.antes
                if poner is not None:
                    poner(c, pl.herr_holgura)
        return _Ctx()

    def con_limites_herramienta(self):
        """Contexto: los límites de los joints de las herramientas (_lim_herr, AUTONOMO_FR5_LIMITES_DEG)."""
        pl = self

        class _Ctx:
            def __enter__(self):
                self.antes = (pl.lo, pl.hi)
                pl.lo, pl.hi = pl._lim_herr
                return pl

            def __exit__(self, *a):
                pl.lo, pl.hi = self.antes
        return _Ctx()

    def _en_zona(self, Q):
        """¿Postura (o lote (N, 6)) en rad, convenio del MJCF, en una zona prohibida (FR5_ZONAS_PROHIBIDAS_DEG)?"""
        from skill_shield.hardware.fr5_servo import en_zona_prohibida
        return en_zona_prohibida(self._signo_fr5 * np.degrees(np.asarray(Q, float)) + self._offset_fr5, self._zonas)

    def _holguras_mano(self):
        """(con la mesa de verdad, con el «suelo» de la dejada de pie) de la mano en el tramo que se comprueba."""
        if self._holgura_mano is None:
            return self.holgura_mesa_mano, self.holgura_dejada_de_pie
        return self._holgura_mano, min(self.holgura_dejada_de_pie, self._holgura_mano)

    # ── ¿vale esta postura? ──
    def motivo(self, q):
        """None si la postura q vale; si no, por qué (texto)."""
        q = np.asarray(q, float)
        fuera = np.maximum(self.lo - q, q - self.hi)
        if np.any(fuera > 0):
            k = int(np.argmax(fuera))
            return f"J{k + 1} se sale de su recorrido ({math.degrees(q[k]):.0f}°)"
        if self._zonas and self._en_zona(q):
            return ("J5/J6 en una zona prohibida (FR5_ZONAS_PROHIBIDAS_DEG: la mano o la cámara de la muñeca darían "
                    "con el giro del J4)")
        marcos = self.c.fk_marcos(q)
        for a, b, pen in self.modelo.colisiones(q, marcos):
            if "mano" in (a, b):               # la mano la mira choque_mano, con sus mallas
                continue
            return f"{NOMBRES.get(a, a)} choca con {NOMBRES.get(b, b)} ({pen * 100:.1f} cm)"
        m = None if self._choque_libre(q, marcos) else self.choque.motivo(q)
        if m:
            return m
        if self._losas:                                  # mundo simple: mesas = losas
            m = self._motivo_losas(q, marcos)
            if m:
                return m
        if self._suelo is not None or self._discos:
            Tb = marcos[5]
            h_mesa, h_pie = self._holguras_mano()
            for pts, que, tol in ((self._mano_pts, "la mano", -h_mesa),
                                  (self._carga, self._que_carga, 2 * self.margen_suave)):   # apoyada: sí toca
                if pts is None:
                    continue
                P_ = pts @ Tb[:3, :3].T + Tb[:3, 3]
                if que == "la mano":
                    # la holgura con la mesa solo donde hay mesa de verdad (discos: la pelota apoyada).
                    # En la dejada DE PIE (se suelta en el aire delante de una hoja) el «suelo» es lo que se ve a la
                    # altura de la pelota (la propia hoja): basta con no bajar de la pelota (+ HOLGURA_DEJADA_DE_PIE).
                    # Con 2 cm ahí, una pelota de 6,6 cm se dejaba y una de 6,5 no
                    t_m, t_p = np.full(len(P_), tol), np.full(len(P_), -h_pie)
                    if self._mano_dedos is not None and len(self._mano_dedos) == len(P_):
                        t_m[self._mano_dedos] = -self._holgura_dedos          # los dedos pueden rozar el apoyo
                        t_p[self._mano_dedos] = -min(h_pie, self._holgura_dedos)
                    z0 = np.zeros(len(P_))
                    bajo = (self._mascara_suelo(P_ + np.c_[z0, z0, t_m], solo_discos=True).any()
                            or self._bajo_suelo(P_ + np.c_[z0, z0, t_p]))
                    if bajo:
                        # ¿es la cámara de la muñeca (en su lengüeta, a ~11 cm del eje de la brida)? Que se sepa
                        cam = self._mascara_camara(pts)
                        if cam is not None and cam.any() and not (
                                self._mascara_suelo((P_ + np.c_[z0, z0, t_m])[~cam], solo_discos=True).any()
                                or self._bajo_suelo((P_ + np.c_[z0, z0, t_p])[~cam])):
                            que = "la cámara de la muñeca"
                else:
                    bajo = self._bajo_suelo(P_ + np.array([0.0, 0.0, tol]))
                if bajo:
                    return f"{que} bajaría de la mesa (por debajo de la pelota)"
            if self._discos:
                # el brazo tampoco: antes solo se miraba la mano y el antebrazo podía meterse
                # en la cajonera dentro de la zona de la pelota (ahí los cubos de la mesa no cuentan)
                for marco, pts, nombre in self._brazo_pts:
                    T = marcos[marco]
                    if self._bajo_suelo(pts @ T[:3, :3].T + T[:3, 3], solo_discos=True):
                        return f"{nombre} se metería en la mesa (por debajo de la pelota)"
                for cap in self.modelo.capsulas(q, marcos):
                    if cap.nombre in ("base", "mano") or self._con_malla(cap):
                        continue
                    n = max(2, int(math.ceil(np.linalg.norm(cap.b - cap.a) / 0.02)) + 1)
                    pts = cap.a + np.linspace(0.0, 1.0, n)[:, None] * (cap.b - cap.a) - np.array([0.0, 0.0, cap.r])
                    if self._bajo_suelo(pts, solo_discos=True):
                        return f"{NOMBRES.get(cap.nombre, cap.nombre)} se metería en la mesa (por debajo de la pelota)"
        if self._mapa_libre(q, marcos):                  # ya comprobado (en lote, exacto): no choca
            return None
        for arbol, margen, m_brazo, donde in (
                (self._arbol, self.margen_mapa, self.margen_mapa_brazo, "un obstáculo del mapa"),
                (self._arbol_suave, self.margen_suave, self.margen_suave, "la superficie de apoyo")):
            if arbol is None:
                continue
            umbral = margen + 0.5 * self._res
            Tb = marcos[5]
            for pts, que in ((self._mano_pts, "la mano"), (self._carga, self._que_carga)):
                if pts is None:
                    continue
                # con tope: solo importa si algo está más cerca que el umbral (~8 veces más rápido)
                d, i = arbol.query(pts @ Tb[:3, :3].T + Tb[:3, 3], distance_upper_bound=umbral)
                if float(np.min(d)) < umbral:
                    if arbol is self._arbol and len(self._choques) < 5000:
                        self._choques.append(arbol.data[i[int(np.argmin(d))]])
                    return f"{que} toca {donde}"
            if self._brazo_pts:
                # el brazo con los puntos de sus MALLAS: la cápsula «brazo» va por la línea
                # entre joints, pero el tramo del brazo del FR5 va desplazado ~14 cm de ella
                for marco, pts, nombre in self._brazo_pts:
                    T = marcos[marco]
                    u = self.margen_mapa_malla + 0.5 * self._res
                    d, _ = arbol.query(pts @ T[:3, :3].T + T[:3, 3], distance_upper_bound=u)
                    if float(np.min(d)) < u:
                        return f"{nombre} toca {donde}"
            for cap in self.modelo.capsulas(q, marcos):
                if cap.nombre == "base" or (cap.nombre == "mano" and self._mano_pts is not None):
                    continue
                if self._con_malla(cap):
                    continue                              # ya mirados con sus mallas
                n = max(2, int(math.ceil(np.linalg.norm(cap.b - cap.a) / 0.02)) + 1)
                pts = cap.a + np.linspace(0.0, 1.0, n)[:, None] * (cap.b - cap.a)
                u = cap.r + m_brazo + 0.5 * self._res
                d, _ = arbol.query(pts, distance_upper_bound=u)
                if float(np.min(d)) < u:
                    return f"{NOMBRES.get(cap.nombre, cap.nombre)} toca {donde}"
        return None

    def _motivo_losas(self, q, marcos):
        """Mano, lo que lleva y brazo contra las mesas (losas), cada uno con su holgura."""
        Tb = marcos[5]
        for pts, que, h in ((self._mano_pts, "la mano", self._holguras_mano()[0]),
                            (self._carga, self._que_carga, -2 * self.margen_suave)):   # apoyada: sí toca
            if pts is None or not len(pts):
                continue
            P = pts @ Tb[:3, :3].T + Tb[:3, 3]
            d = self._mano_dedos if que == "la mano" else None
            if d is not None and len(d) == len(P):                   # los dedos pueden rozar el apoyo
                malo = (MT.mascara_losas(self._losas, P[~d], h).any()
                        or MT.mascara_losas(self._losas, P[d], self._holgura_dedos).any())
            else:
                malo = MT.mascara_losas(self._losas, P, h).any()
            if malo:
                return f"{que} tocaría la mesa (holgura {100 * max(h, 0.0):.0f} cm)"
        for marco, pts, nombre in self._brazo_pts:
            T = marcos[marco]
            if MT.mascara_losas(self._losas, pts @ T[:3, :3].T + T[:3, 3], self.holgura_mesa_brazo).any():
                return f"{nombre} tocaría la mesa"
        for cap in self.modelo.capsulas(q, marcos):
            if cap.nombre in ("base", "mano") or self._con_malla(cap):
                continue
            n = max(2, int(math.ceil(np.linalg.norm(cap.b - cap.a) / 0.02)) + 1)
            pts = cap.a + np.linspace(0.0, 1.0, n)[:, None] * (cap.b - cap.a)
            if MT.mascara_losas(self._losas, pts, cap.r + self.holgura_mesa_brazo).any():
                return f"{NOMBRES.get(cap.nombre, cap.nombre)} tocaría la mesa"
        return None

    def _mascara_losas(self, P, holgura=0.0):
        """Para cuRobo (mundo.py): puntos dentro de alguna mesa."""
        return MT.mascara_losas(self._losas, P, holgura)

    # ── IK ──
    def _coste(self, q, q_ref):
        return float(np.sum(PESOS_IK * np.abs(np.asarray(q) - np.asarray(q_ref))))

    def ik(self, T_tool, q_ref, n=2, razones=None):
        """Hasta n soluciones VÁLIDAS (dentro de límites, sin choques), de la que menos mueve a la
        que más. razones (Counter): se apunta por qué no vale cada una de las demás."""
        sols = sorted(self.c.ik_analitica(T_tool, q_ref, incluir_fuera_de_limites=True),
                      key=lambda q: self._coste(q, q_ref))
        out = []
        for q in sols:
            m = self.motivo(q)
            if m is None:
                out.append(np.asarray(q, float))
                if len(out) >= n:
                    break
            elif razones is not None:
                razones[_tipo_razon(m)] += 1
        if not sols and razones is not None:
            razones["el brazo no llega"] += 1
        return out

    def ik_lote(self, poses, q_ref, n=2, razones=None):
        """ik() de muchas poses a la vez: primero TODAS las soluciones de la IK analítica, se
        descartan las que se salen de los límites (sin calcular nada más) y las demás se comprueban contra
        el mapa y la mano↔brazo EN LOTE (GPU si hay, comprobador_lote) antes de mirar una a una con motivo(),
        que ya encuentra el resultado hecho. Mismo resultado que llamar a ik() con cada pose."""
        sols = [sorted(self.c.ik_analitica(T, q_ref, incluir_fuera_de_limites=True),
                       key=lambda q: self._coste(q, q_ref)) for T in poses]
        planas = [np.asarray(q, float) for ss in sols for q in ss]
        if planas:
            Q = np.array(planas)
            dentro = np.all((Q >= self.lo) & (Q <= self.hi), axis=1)
            if self._zonas:
                dentro &= ~self._en_zona(Q)
            Q = Q[dentro]
            for k0 in range(0, len(Q), self.lote_ik):
                self.prefiltrar(Q[k0:k0 + self.lote_ik])
        out = []
        for ss in sols:
            val = []
            for q in ss:
                m = self.motivo(q)
                if m is None:
                    val.append(np.asarray(q, float))
                    if len(val) >= n:
                        break
                elif razones is not None:
                    razones[_tipo_razon(m)] += 1
            if not ss and razones is not None:
                razones["el brazo no llega"] += 1
            out.append(val)
        return out

    def _ik_cercana(self, T_tool, q_prev):
        sols = self.c.ik_analitica(T_tool, q_prev, incluir_fuera_de_limites=True)   # el límite lo dice motivo()
        if not sols:
            return None
        return min(sols, key=lambda q: float(np.max(np.abs(np.asarray(q) - q_prev))))

    # ── tramos ──
    def recta(self, q0, p_loc, destino, nombre="tramo recto", paso_m=0.01):
        """Lleva el punto p_loc (marco de mano_mount) en línea recta hasta destino (mundo), con la
        orientación de la mano FIJA. Lista de posturas (la primera es q0)."""
        q0 = np.asarray(q0, float)
        Tt = self.c.fk_marcos(q0)[6]
        R = Tt[:3, :3]
        p0 = R @ p_loc + Tt[:3, 3]
        destino = np.asarray(destino, float)
        n = max(1, int(math.ceil(np.linalg.norm(destino - p0) / paso_m)))
        qs = [q0]
        for k in range(1, n + 1):                        # primero la IK de toda la recta…
            p = p0 + (destino - p0) * (k / n)
            q = self._ik_cercana(T_de(R, p - R @ p_loc), qs[-1])
            if q is None:
                raise ErrorPlan(f"{nombre}: el robot no llega ({np.round(p, 3).tolist()} m)")
            if float(np.max(np.abs(q - qs[-1]))) > self.salto_max:
                raise ErrorPlan(f"{nombre}: no se puede seguir la recta sin un salto (el brazo se "
                                "estiraría del todo o la muñeca pasaría por una singularidad)")
            qs.append(np.asarray(q, float))
        for _, m in self.motivos(qs[1:]):                # …luego las comprobaciones, en lotes (GPU)
            if m:
                raise ErrorPlan(f"{nombre}: {m}")
        qs = np.array(qs)
        self.comprobar_continuo(qs, nombre)
        return qs

    def _puntos_holgura(self, q):
        """Puntos (mundo) de mano, lo que lleva y brazo, y la distancia mínima que cada uno tiene que
        guardar con los cubos del mapa (la misma que mira motivo())."""
        marcos = self.c.fk_marcos(np.asarray(q, float))
        Tb, h = marcos[5], 0.5 * self._res
        P, U = [], []
        for pts, u in ((self._mano_pts, self.margen_mapa + h), (self._carga, self.margen_mapa + h)):
            if pts is not None and len(pts):
                p = pts[::3] @ Tb[:3, :3].T + Tb[:3, 3]
                P.append(p); U.append(np.full(len(p), u))
        for marco, pts, _ in self._brazo_pts:
            p = pts[::2] @ marcos[marco][:3, :3].T + marcos[marco][:3, 3]
            P.append(p); U.append(np.full(len(p), self.margen_mapa_malla + h))
        for cap in self.modelo.capsulas(q, marcos):
            if cap.nombre == "base" or (cap.nombre == "mano" and self._mano_pts is not None) or self._con_malla(cap):
                continue
            n = max(2, int(math.ceil(np.linalg.norm(cap.b - cap.a) / 0.03)) + 1)
            p = cap.a + np.linspace(0.0, 1.0, n)[:, None] * (cap.b - cap.a)
            P.append(p); U.append(np.full(n, cap.r + self.margen_mapa_brazo + h))
        return (np.vstack(P), np.concatenate(U)) if P else (np.zeros((0, 3)), np.zeros(0))

    def _holgura(self, q):
        P, U = self._puntos_holgura(q)
        if self._arbol is None or not len(P):
            return np.inf, P
        md = self._mapa_dist()
        if md is not None:
            # con el mapa de distancias: cada punto tiene su holgura entre est y est + 2h; la mínima
            # solo puede estar entre los que tienen est ≤ mín + 2h → búsqueda exacta solo de esos pocos
            est = md.leer(P) - md.h - U
            e0 = float(est.min())
            if e0 >= 0.25:
                return e0, P
            cerca = est <= e0 + 2.0 * md.h
            d, _ = self._arbol.query(P[cerca], distance_upper_bound=float(U[cerca].max()) + 0.25)
            return float(np.min(np.minimum(d, 10.0) - U[cerca])), P
        d, _ = self._arbol.query(P, distance_upper_bound=float(U.max()) + 0.25)
        return float(np.min(np.minimum(d, 10.0) - U)), P

    def comprobar_continuo(self, qs, nombre="tramo"):
        """Entre cada dos posturas seguidas de qs (que ya valen): si algún punto se mueve más
        de lo que le sobra de holgura, se mira la postura de en medio (y así, partiendo en dos, hasta
        subdiv_max veces). ErrorPlan si algo choca entre medias."""
        if not self.continuo or self._arbol is None or len(qs) < 2:
            return
        hs = [self._holgura(q) for q in qs]

        def entre(qa, qb, ha, hb, prof):
            delta = float(np.max(np.linalg.norm(hb[1] - ha[1], axis=1))) if len(ha[1]) else 0.0
            if min(ha[0], hb[0]) >= 0.5 * delta or prof >= self.subdiv_max:
                return
            qm = 0.5 * (qa + qb)
            m = self.motivo(qm)
            if m:
                raise ErrorPlan(f"{nombre}: {m} (entre dos posturas del tramo)")
            hm = self._holgura(qm)
            entre(qa, qm, ha, hm, prof + 1)
            entre(qm, qb, hm, hb, prof + 1)
        for k in range(len(qs) - 1):
            entre(np.asarray(qs[k], float), np.asarray(qs[k + 1], float), hs[k], hs[k + 1], 0)

    def articular(self, q0, q1, nombre="tramo"):
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        n = max(1, int(math.ceil(float(np.max(np.abs(q1 - q0))) / self.paso)))
        qs = q0 + (q1 - q0) * np.linspace(0.0, 1.0, n + 1)[:, None]
        for _q, m in self.motivos(qs[1:]):
            if m:
                raise ErrorPlan(f"{nombre}: {m}")
        self.comprobar_continuo(qs, nombre)
        return qs

    def _palma(self, q):
        T = self.c.fk_marcos(np.asarray(q, float))[6]
        return T[:3, :3] @ OFFSET_PALMA_ORCA + T[:3, 3]

    def tramo_por_alto(self, q0, q1, nombre="tramo"):
        """De q0 a q1 POR ARRIBA: la palma sube en vertical (orientación fija) hasta una altura
        que pasa por encima de todo lo del mapa en el pasillo entre las dos, se traslada (articular)
        y baja en vertical. Así el brazo no barre la mesa en arco, que es lo que pasaba yendo directo."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        p0, p1 = self._palma(q0), self._palma(q1)
        z_sitio = max(p0[2], p1[2])
        # cada punta sube SOLO hasta pasar por encima de lo que hay en el pasillo (no hasta la altura de la
        # otra punta: subir 40 cm desde encima de la pelota dobla la muñeca contra el antebrazo)
        z = min(p0[2], p1[2])
        if self._arbol is not None and len(self._arbol.data):
            V = self._arbol.data
            # el pasillo: lo que está (en planta) a menos de alto_pasillo del segmento entre las dos palmas
            ab = p1[:2] - p0[:2]
            t = np.clip((V[:, :2] - p0[:2]) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)
            en = np.linalg.norm(V[:, :2] - (p0[:2] + t[:, None] * ab), axis=1) < self.alto_pasillo
            if en.any():
                z = max(z, float(V[en, 2].max()) + 0.5 * self._res + self.alto_margen)
        if z > z_sitio + self.alto_max:
            raise ErrorPlan(f"{nombre}: por arriba habría que subir {100 * (z - z_sitio):.0f} cm")
        a = self.recta(q0, OFFSET_PALMA_ORCA, p0 + [0.0, 0.0, z - p0[2]], f"{nombre} (subir)") \
            if z - p0[2] > 0.01 else q0[None]
        c = self.recta(q1, OFFSET_PALMA_ORCA, p1 + [0.0, 0.0, z - p1[2]], f"{nombre} (bajar)") \
            if z - p1[2] > 0.01 else q1[None]
        b = self.articular(a[-1], c[-1], nombre)
        return np.vstack([a, b[1:], c[::-1][1:]])

    def _crear_curobo(self, g):
        import os
        try:
            from skill_shield.autonomo.curobo_fr5.planificador import PlanificadorCuRobo
            z0 = getattr(self.modelo.entorno, "z_suelo", None)
            z0 = g.get("SOPORTE_SUELO_Z", -0.975) if z0 is None else z0
            lim = g.get("AUTONOMO_MAPA_LIMITES") or ((-1.0, 0.6), (-1.6, 0.4), (z0, 0.9))
            ruta = g.get("AUTONOMO_CUROBO_ROBOT", "curobo_fr5/fr5_orca.yml")
            if not os.path.isabs(ruta):
                ruta = os.path.join(os.path.dirname(os.path.abspath(g.get("RUTA_XML", "."))), "..", "..", ruta)
            # cuRobo con la MISMA geometría y márgenes que las comprobaciones de aquí: el mundo
            # inflado con el margen del brazo, las esferas de la mano con lo que le falta hasta el de la mano,
            # y la pelota cogida como esferas de mano_mount. Así lo que propone casi siempre pasa motivo().
            return PlanificadorCuRobo(os.path.normpath(ruta), self.modelo.entorno, lim,
                                      float(g.get("AUTONOMO_MAPA_RES", 0.02)),
                                      margen_entorno=self.margen_mapa_malla,
                                      margen_mundo=self.margen_mapa_malla,
                                      margen_mano_extra=max(0.0, self.margen_mapa - self.margen_mapa_malla),
                                      esferas_mano=self._esferas_carga(g),
                                      max_goalset=int(g.get("AUTONOMO_CUROBO_MAX_GOALSET", 16)),
                                      motor_esdf=str(g.get("AUTONOMO_MAPA_ESDF_MOTOR", "auto")),
                                      margen_objetivo=float(g.get("AUTONOMO_CUROBO_PELOTA_OBSTACULO_MARGEN", 0.0)),
                                      # la mano contra el propio brazo (giro del J4 incluido), como choque_mano
                                      holgura_propia=max(0.0, float(g.get("AUTONOMO_CUROBO_MANO_HOLGURA", 0.033))
                                                         - max(0.0, self.margen_mapa - self.margen_mapa_malla)),
                                      intentos=int(g.get("AUTONOMO_CUROBO_INTENTOS", 4)),
                                      semillas=int(g.get("AUTONOMO_CUROBO_SEMILLAS", 8)),
                                      desconocido_extra=g.get("AUTONOMO_CUROBO_DESCONOCIDO_EXTRA", 0.02),
                                      activacion=g.get("AUTONOMO_CUROBO_ACTIVACION"),
                                      cuda_graph=bool(g.get("AUTONOMO_CUROBO_CUDA_GRAPH", False)))
        except Exception as e:
            global _AVISO_CUROBO
            self._curobo_no_disponible = str(e)          # se dice en la web en cada plan
            if _AVISO_CUROBO != str(e):                   # una vez (no en cada planificador que se cree)
                _AVISO_CUROBO = str(e)
                print(f"⚠️  Tarea: cuRobo no disponible ({e}): planifico con el planificador propio.")
            return None

    def _esferas_carga(self, g):
        """[(centro en mano_mount, radio)] de la pelota cogida en cada forma de cogerla que está
        activa (AUTONOMO_TAREA_PELOTA_MODOS), para añadirla a las esferas de la mano de cuRobo."""
        r = 0.5 * float(_g(g, "AUTONOMO_CUROBO_PELOTA_DIAMETRO", 0.07))
        out = []
        for m in self.pel_modos:
            try:
                if m == "pinza":
                    pz = self.pinza(2 * r)
                    if pz is not None:
                        out.append((np.asarray(pz["punto"], float), r))
                elif m in ("rodeándola", "con los dedos"):
                    extra = self.pel_dedos if m == "con los dedos" else 0.0
                    out.append((OFFSET_PALMA_ORCA + np.array([-(r + self.pel_holgura + extra), 0.0, 0.0]), r))
            except Exception as e:
                print(f"⚠️  Tarea: no puedo poner la pelota cogida en cuRobo ({m}: {e}).")
        return out

    @_cronometrado("curobo")
    def _goalset(self, q0, opciones, nombre, mano=None):
        """cuRobo elige en la GPU, de una vez, la mejor de las opciones de un sitio (su pose de la mano) y el
        camino desde q0 (plan_goalset). Se acepta solo si acaba en la MISMA postura que la opción (cuRobo podría
        llegar a la misma pose con otra configuración del brazo, y la bajada está calculada desde la de la opción)
        y si el camino pasa todas las comprobaciones de aquí. (índice, posturas) o None."""
        cu = self.curobo
        if cu is None or not hasattr(cu, "plan_goalset") or len(opciones) < 2:
            return None
        Ts = [self.c.fk_marcos(np.asarray(op[0], float))[6] for op in opciones]
        self.curobo_intentos += 1
        try:
            with self.con_mano(*(mano or (None, None))):
                self._mundo_curobo(cu, nombre)
                r = cu.plan_goalset(q0, Ts)
                if r is None:
                    self._curobo_no_sirve()
                    return None
                idx, qs = r
                q_op = np.asarray(opciones[idx][0], float)
                if float(np.max(np.abs(qs[-1] - q_op))) > math.radians(3.0):
                    self.curobo_rechazos += 1
                    self._curobo_no_sirve()
                    return None                          # otra configuración del brazo: no empalma con la bajada
                qs = np.vstack([qs[:-1], q_op[None]])
                qs = self._densificar(qs)
                for q in qs[1:]:
                    m = self.motivo(q)
                    if m:
                        self.curobo_rechazos += 1
                        self._curobo_no_sirve()
                        return None
                self.comprobar_continuo(qs, nombre)
        except ErrorPlan:
            self.curobo_rechazos += 1
            self._curobo_no_sirve()
            return None
        except Exception as e:                           # la GPU nunca debe tumbar el plan
            self._pausar_curobo(e)
            return None
        self.tramos_curobo += 1
        self.goalsets_curobo = getattr(self, "goalsets_curobo", 0) + 1
        return idx, qs

    def _densificar(self, qs):
        """Posturas intermedias para que ningún joint salte más de self.paso entre dos seguidas."""
        out = [np.asarray(qs[0], float)]
        for a, b in zip(qs[:-1], qs[1:]):
            n = max(1, int(np.ceil(float(np.max(np.abs(b - a))) / self.paso)))
            out += [a + (b - a) * (k / n) for k in range(1, n + 1)]
        return np.array(out)

    def objetivo_curobo(self, nombre):
        """La pelota objetivo (dict(c, r)) si en este tramo es obstáculo para cuRobo: solo en los tramos de
        AUTONOMO_CUROBO_PELOTA_OBSTACULO_TRAMOS («ir a la pelota») y con la mano SIN carga. Si no, None."""
        if not self.obj_curobo or self._objetivo_curobo is None or self._carga is not None:
            return None
        return self._objetivo_curobo if str(nombre) in self.obj_curobo_tramos else None

    def _mundo_curobo(self, cu, nombre):
        """Carga en cuRobo el mundo actual (y, en los tramos que toca, la pelota objetivo como obstáculo)."""
        clave = (id(self), getattr(self, "_version_mundo", 0), id(self._arbol), id(self._visto))
        obj = self.objetivo_curobo(nombre)
        if obj is None:
            cu.actualizar_mundo(self, clave=clave)
        else:
            cu.actualizar_mundo(self, clave=clave, objetivo=obj)

    @_cronometrado("curobo")
    def tramo_curobo(self, q0, q1, nombre="tramo"):
        """El tramo que propone cuRobo, VERIFICADO aquí postura a postura (mano con su postura
        y su carga, suelo de las mesas, J4…) y entre medias. ErrorPlan si no hay o no vale."""
        self.curobo_intentos += 1
        try:
            self._mundo_curobo(self.curobo, nombre)
            qs = self.curobo.plan(q0, q1)
        except Exception as e:                           # la GPU nunca debe tumbar el plan
            self._pausar_curobo(e)
            raise ErrorPlan(f"{nombre}: cuRobo falló") from e
        if qs is None:
            self._curobo_no_sirve()
            raise ErrorPlan(f"{nombre}: cuRobo no encuentra camino")
        qs = self._densificar(qs)
        for q in qs[1:]:
            m = self.motivo(q)
            if m:
                self.curobo_rechazos += 1
                self._curobo_no_sirve()
                raise ErrorPlan(f"{nombre}: el camino de cuRobo no pasa las comprobaciones ({m})")
        try:
            self.comprobar_continuo(qs, nombre)
        except ErrorPlan:
            self._curobo_no_sirve()
            raise
        return qs

    def conectar(self, q0, q1, q_via=None, nombre="tramo"):
        """cuRobo (si está); si no, por arriba (si se puede); si no, articular de q0 a q1; si choca,
        pasando por q_via; si también, rodeando (paso 8)."""
        if self.curobo is not None:
            try:
                qs = self.tramo_curobo(q0, q1, nombre)
                self.tramos_curobo += 1
                return qs
            except ErrorPlan:
                pass
        alto = None
        if self.por_alto:
            try:
                alto = self.tramo_por_alto(q0, q1, nombre)
            except ErrorPlan:
                alto = None
        if alto is not None and self._visto is not None:
            # por arriba es lo preferido, salvo que pase claramente más por lo que la cámara no ha
            # visto que el camino directo
            try:
                directo = self.articular(q0, q1, nombre)
                if self.desconocido(alto) > self.desconocido(directo) + 0.10:
                    return directo
            except ErrorPlan:
                pass
        if alto is not None:
            self.tramos_por_alto += 1
            return alto
        try:
            return self.articular(q0, q1, nombre)
        except ErrorPlan as e:
            if q_via is not None and not (np.allclose(q_via, q0) or np.allclose(q_via, q1)):
                try:
                    a = self.articular(q0, q_via, nombre)
                    return np.vstack([a, self.articular(q_via, q1, nombre)[1:]])
                except ErrorPlan:
                    pass
            if not (self.rodeo and self._permitir_rodeo) or self._rodeo_resto <= 0:
                raise e
            if self.curobo is not None and not self.rrt_con_curobo:
                # con cuRobo en la GPU, el RRT en CPU (6-25 s) no aporta: cuRobo ya ha buscado rodeos
                raise e
            qs = self.rodear(q0, q1, min(self.rodeo_s, self._rodeo_resto))
            if qs is None:
                raise ErrorPlan(f"{nombre}: el camino directo choca ({str(e).split(': ', 1)[-1]}) y no "
                                f"encuentro un rodeo") from e
            self.rodeos += 1
            return qs

    # ── rodear obstáculos (paso 8): RRT-Connect en el espacio de joints + atajos ──
    def _libre_tramo(self, qa, qb):
        n = max(1, int(math.ceil(float(np.max(np.abs(qb - qa))) / self.paso)))
        for _, m in self.motivos(qa + (qb - qa) * (np.arange(1, n + 1) / n)[:, None]):
            if m is not None:
                return False
        try:
            self.comprobar_continuo(qa + (qb - qa) * np.linspace(0.0, 1.0, n + 1)[:, None])
        except ErrorPlan:
            return False
        return True

    @_cronometrado("rodeos")
    def rodear(self, qa, qb, t_max):
        """Camino libre de qa a qb (posturas cada AUTONOMO_TAREA_PASO_DEG) o None si no lo
        encuentra en t_max s. Dos árboles (desde cada punta) que crecen hacia posturas al azar
        hasta tocarse; luego se acorta con atajos rectos."""
        t0 = time.monotonic()
        qa, qb = np.asarray(qa, float), np.asarray(qb, float)
        eps = math.radians(10.0)
        arboles = [([qa], [-1]), ([qb], [-1])]

        def cercano(nodos, q):
            return int(np.argmin(np.max(np.abs(np.asarray(nodos) - q), axis=1)))

        def extender(arbol, q):
            nodos, padres = arbol
            i = cercano(nodos, q)
            d = q - nodos[i]
            m = float(np.max(np.abs(d)))
            nuevo = q if m <= eps else nodos[i] + d * (eps / m)
            if not self._libre_tramo(nodos[i], nuevo):
                return "atascado", None
            nodos.append(nuevo)
            padres.append(i)
            return ("llegado" if m <= eps else "avanza"), len(nodos) - 1

        def camino(arbol, i):
            nodos, padres = arbol
            out = []
            while i >= 0:
                out.append(nodos[i])
                i = padres[i]
            return out[::-1]

        a, b = 0, 1
        while time.monotonic() - t0 < t_max:
            q_r = qb if self._rng.random() < 0.1 and a == 0 else (
                qa if self._rng.random() < 0.1 else self.lo + (self.hi - self.lo) * self._rng.random(6))
            r, ia = extender(arboles[a], q_r)
            if r != "atascado":
                q_nuevo = arboles[a][0][ia]
                while True:                                  # el otro árbol va a por él
                    r2, ib = extender(arboles[b], q_nuevo)
                    if r2 != "avanza":
                        break
                if r2 == "llegado":
                    pa, pb = camino(arboles[a], ia), camino(arboles[b], ib)
                    ruta = pa + pb[::-1][1:] if a == 0 else pb + pa[::-1][1:]
                    return self._acortar(ruta, t0, t_max)
            a, b = b, a
        self._rodeo_resto -= time.monotonic() - t0
        return None

    def _acortar(self, ruta, t0, t_max):
        ruta = [np.asarray(q, float) for q in ruta]
        for _ in range(60):
            if len(ruta) <= 2 or time.monotonic() - t0 > t_max + 2.0:
                break
            i, j = sorted(self._rng.choice(len(ruta), 2, replace=False))
            if j - i >= 2 and self._libre_tramo(ruta[i], ruta[j]):
                ruta = ruta[:i + 1] + ruta[j:]
        qs = [ruta[0]]
        for qa_, qb_ in zip(ruta[:-1], ruta[1:]):
            n = max(1, int(math.ceil(float(np.max(np.abs(qb_ - qa_))) / self.paso)))
            qs += [qa_ + (qb_ - qa_) * (k / n) for k in range(1, n + 1)]
        self._rodeo_resto -= time.monotonic() - t0
        return np.array(qs)

    # ── poses ──
    def T_palma(self, T_m, ang, d, a=None, punto=None):
        """mano_mount con la palma a d del marcador en la dirección a (por defecto su normal),
        mirándolo; dedos girados ang alrededor de a. Con 'punto' (en mano_mount), es ese punto
        (p. ej. el de la pinza) el que queda a d del marcador, con la mano igual de orientada."""
        p_m = T_m[:3, 3]
        a = _unit(T_m[:3, 2] if a is None else a)
        u, w = _base_perp(a)
        f = math.cos(ang) * u + math.sin(ang) * w
        R = np.column_stack([a, f, np.cross(a, f)])      # +X de mano_mount = −normal de la palma
        return T_de(R, p_m + a * d - R @ (OFFSET_PALMA_ORCA if punto is None else np.asarray(punto, float)))

    def T_punta(self, T_m, ang, d, a=None, punta=None, eje=None):
        """mano_mount con la punta del destornillador a d del marcador en la dirección a,
        apuntando a él; la mano girada ang alrededor del eje del destornillador.
        punta/eje: los de la herramienta cogida (mano_mount); None = el destornillador virtual de config."""
        punta = self.punta if punta is None else np.asarray(punta, float)
        eje = self.eje if eje is None else _unit(eje)
        p_m = T_m[:3, 3]
        a = _unit(T_m[:3, 2] if a is None else a)
        R = _rot_eje(-a, ang) @ _alinear(eje, -a)
        return T_de(R, p_m + a * d - R @ punta)

    def girar(self, q0, ang, nombre="girar", paso_rad=math.radians(3.0), punta_l=None, eje_l=None):
        """Gira la mano ang alrededor del eje del destornillador, con la punta quieta."""
        punta_l = self.punta if punta_l is None else np.asarray(punta_l, float)
        eje_l = self.eje if eje_l is None else _unit(eje_l)
        q0 = np.asarray(q0, float)
        Tt = self.c.fk_marcos(q0)[6]
        R0 = Tt[:3, :3]
        punta = R0 @ punta_l + Tt[:3, 3]
        eje = R0 @ eje_l
        n = max(1, int(math.ceil(abs(ang) / paso_rad)))
        qs = [q0]
        for k in range(1, n + 1):
            R = _rot_eje(eje, ang * k / n) @ R0
            q = self._ik_cercana(T_de(R, punta - R @ punta_l), qs[-1])
            if q is None:
                raise ErrorPlan(f"{nombre}: el robot no llega")
            if float(np.max(np.abs(q - qs[-1]))) > self.salto_max:
                raise ErrorPlan(f"{nombre}: no se puede girar sin un salto de la muñeca")
            m = self.motivo(q)
            if m:
                raise ErrorPlan(f"{nombre}: {m}")
            qs.append(np.asarray(q, float))
        qs = np.array(qs)
        self.comprobar_continuo(qs, nombre)
        return qs

    def _vueltas(self):
        return [2 * math.pi * k / self.n_vueltas for k in range(self.n_vueltas)]

    def _direcciones(self, z):
        """Direcciones de acercamiento por grupos de inclinación respecto a la normal del marcador:
        [(grados, [direcciones])], de la normal (0°) hasta inclinacion_max. No hace falta llegar
        de frente: si la muñeca no da para tanto, se llega algo de lado."""
        z = _unit(z)
        u, w = _base_perp(z)
        grupos = [(0.0, [z])]
        inc = self.inc_paso
        while inc <= self.inc_max + 1e-9:
            r = math.radians(inc)
            grupos.append((inc, [math.cos(r) * z + math.sin(r) * (math.cos(az) * u + math.sin(az) * w)
                                 for az in np.linspace(0, 2 * math.pi, self.n_azimut, endpoint=False)]))
            inc += self.inc_paso
        return grupos

    @_cronometrado("llegadas")
    def _opciones(self, T_m, q_ref, T_pose, intentar, todas=False, angulos=None):
        """Hasta n_opciones formas distintas de llegar (q de llegada, resultado de intentar,
        inclinación), de menos a más inclinadas y, dentro de cada inclinación, de la que menos
        mueve el brazo a la que más. intentar(q_llegada, a) da el tramo recto o el ciclo de uso
        (ErrorPlan si no se puede). Varias, por si el tramo para ir hasta allí choca.
        angulos(a): los giros de la mano que se prueban llegando por a (None: las vueltas de siempre)."""
        giros = (lambda a: self._vueltas()) if angulos is None else angulos
        razones, fallos = Counter(), Counter()
        opciones = []
        grupos = self._direcciones(T_m[:3, 2])
        n_op = self.n_opciones_gpu if (self.curobo is not None and hasattr(self.curobo, "plan_goalset")) \
            else self.n_opciones
        if todas:
            # todas las inclinaciones a la vez (pelotas): la mejor es la que menos mueve el
            # brazo, con un poco de preferencia por llegar derecho; de arriba, de lado o como sea.
            # todas las IK en lote; y, si hay que afinar con la cámara al llegar, coste por la
            # parte del objeto que el brazo le tape (por encima de tapada_max, al final de la lista)
            claves = [(inc, a, ang) for inc, dirs in grupos for a in dirs for ang in giros(a)]
            cands = []
            for (inc, a, _ang), qls in zip(claves, self.ik_lote([T_pose(a, ang) for _inc, a, ang in claves],
                                                                 q_ref, 2, razones)):
                for q_l in qls:
                    cands.append((self._coste(q_l, q_ref) + self.pref_derecho * math.radians(inc)
                                  + self._coste_tapada(q_l), q_l, a, inc))
            cands.sort(key=lambda c: c[0])
            probados = 0
            for _, q_l, a, inc in cands:
                if any(float(np.max(np.abs(q_l - o[0]))) < math.radians(15) for o in opciones):
                    continue
                if probados >= self.n_probar * 3:
                    break
                probados += 1
                try:
                    opciones.append((q_l, intentar(q_l, a), inc))
                except ErrorPlan as e:
                    fallos[str(e)] += 1
                    continue
                if len(opciones) >= n_op:
                    break
            return opciones, (razones, fallos)
        for g_i, (inc, dirs) in enumerate(grupos):
            cands = []
            claves = [(a, ang) for a in dirs for ang in giros(a)]
            for (a, _ang), qls in zip(claves, self.ik_lote([T_pose(a, ang) for a, ang in claves], q_ref, 2, razones)):
                for q_l in qls:
                    cands.append((self._coste(q_l, q_ref) + self._coste_tapada(q_l), q_l, a))
            cands.sort(key=lambda c: c[0])
            probados = 0
            for _, q_l, a in cands:
                if any(float(np.max(np.abs(q_l - o[0]))) < math.radians(15) for o in opciones):
                    continue                              # casi igual a otra que ya está
                if probados >= self.n_probar:
                    break
                probados += 1
                try:
                    opciones.append((q_l, intentar(q_l, a), inc))
                except ErrorPlan as e:
                    fallos[str(e)] += 1
                    continue
                if len(opciones) >= n_op:
                    return opciones, (razones, fallos)
            if opciones and g_i + 1 < len(grupos) and inc > 0:
                return opciones, (razones, fallos)        # ya hay: no hace falta inclinarse más
        return opciones, (razones, fallos)

    def _coste_tapada(self, q):
        """Coste de que el brazo, en la postura q, le tape a la cámara el objeto que hay que mirar
        (self._mirar_obj): peso_tapada × parte tapada; si pasa de tapada_max, se va al final de la lista.
        Si se va a afinar con la cámara A (T_cam_afinar), lo que importa es no tapársela a ELLA."""
        T_af = getattr(self, "T_cam_afinar", None)
        if self._mirar_obj is None or (self.T_cam is None and T_af is None) or self.peso_tapada <= 0:
            return 0.0
        f = (self.fraccion_tapada(q, *self._mirar_obj, T_cam=T_af) if T_af is not None
             else self.fraccion_tapada(q, *self._mirar_obj))
        if f is None:
            return 0.0
        return self.peso_tapada * f + (100.0 if f > self.tapada_max else 0.0)

    def _no_encuentro(self, que, info):
        razones, fallos = info
        txt = f"no encuentro cómo {que}"
        if fallos:
            # si hay posturas de llegada que el brazo SÍ alcanza y fallan después (al bajar), ESO es lo que
            # impide el plan: va lo primero. Antes salía primero el motivo «más avanzado» de las que ni se alcanzan
            # (p. ej. «la mano queda demasiado cerca del brazo», aunque fueran 15 de 700) y despistaba
            n = sum(fallos.values())
            txt += (f": {'la' if n == 1 else f'las {n}'} postura{'' if n == 1 else 's'} de llegada que el brazo sí "
                    f"alcanza {'falla' if n == 1 else 'fallan'} después · {fallos.most_common(1)[0][0]}")
            if razones:
                r, c = razones.most_common(1)[0]
                txt += f" (las demás no se alcanzan: {r}, {c} de {sum(razones.values())})"
            return ErrorPlan(txt)
        if razones:
            # lo que pasa en la mayoría, con cuántas, y además el motivo más «avanzado» (motivo() mira en orden:
            # límites → choques → mano → mapa: si alguna postura solo fallaba por el mapa, eso hay que contarlo).
            # Antes solo salía el avanzado como «casi siempre …»: 1 choque con la columna de 394 posturas se
            # leía como el problema, y lo que pasaba era que en 198 el brazo no llegaba (9-dic)
            n = sum(razones.values())
            orden = ("cámara", "la mano queda", "chocaría", "J1-J3", "J4-J6")
            r = min(razones, key=lambda k: (next((i for i, o in enumerate(orden) if o in k), 9), -razones[k]))
            if "cámara" in r:
                # algo que ve la cámara estorba a posturas que el brazo sí alcanza: eso es lo que hay que quitar
                txt += f": {r} ({razones[r]} de {n} posturas; las demás no las alcanza el brazo)"
            else:
                comunes = razones.most_common(2)
                txt += ": " + " · ".join(f"{k} ({c} de {n} posturas)" if i == 0 else f"{k} ({c})"
                                         for i, (k, c) in enumerate(comunes))
                if r not in dict(comunes):
                    txt += f" · la que más cerca estuvo: {r} ({razones[r]})"
            if r.startswith("la muñeca"):
                txt += (" (el marcador está demasiado cerca del robot o mirándolo de frente: aléjalo "
                        "o gíralo un poco)")
        return ErrorPlan(txt)

    def opciones_palma(self, T_m, q_ref, que):
        """[(postura delante del marcador a d_previa, tramo recto hasta d_agarre, inclinación)]."""
        p_m = T_m[:3, 3]
        ops, info = self._opciones(
            T_m, q_ref, lambda a, ang: self.T_palma(T_m, ang, self.d_previa, a),
            lambda q_l, a: self.recta(q_l, OFFSET_PALMA_ORCA, p_m + _unit(a) * self.d_agarre, f"acercar a {que}"))
        if not ops:
            raise self._con_aviso(self._no_encuentro(f"poner la mano delante de {que}", info), p_m,
                                  "acércalo al robot")
        return ops

    def opciones_uso(self, T_m, q_ref, punta=None, eje=None):
        """[(postura delante del punto de uso, fases del ciclo de uso, inclinación)].
        punta/eje: los de la herramienta cogida (mano_mount); None = el destornillador virtual de config."""
        p_m = T_m[:3, 3]

        def ciclo(q_l, a):
            a = _unit(a)
            return self._ciclo_uso(q_l, p_m + a * self.uso_cerca, p_m + a * self.uso_lejos, p_m + a * self.uso_previa,
                                   punta, eje)
        ops, info = self._opciones(T_m, q_ref, lambda a, ang: self.T_punta(T_m, ang, self.uso_previa, a, punta, eje),
                                   ciclo)
        if not ops:
            raise self._con_aviso(self._no_encuentro("usar la herramienta en el punto de uso", info), p_m,
                                  "acércalo al robot")
        return ops

    def _ciclo_uso(self, q_l, cerca, lejos, previa, punta=None, eje=None):
        punta = self.punta if punta is None else np.asarray(punta, float)
        fases = []
        qs = self.recta(q_l, punta, cerca, "acercar la punta")
        fases.append(Fase("Acercar la punta", qs))
        q = qs[-1]
        try:
            signo = 1.0
            self.girar(q, self.uso_giro, punta_l=punta, eje_l=eje)
        except ErrorPlan:
            signo = -1.0                                   # hacia el otro lado (límites, choques…)
        for i in range(self.uso_veces):
            n = f" ({i + 1}/{self.uso_veces})"
            qs = self.girar(q, signo * self.uso_giro, punta_l=punta, eje_l=eje)
            fases.append(Fase("Girar" + n, qs))
            qs = self.recta(qs[-1], punta, lejos, "alejar la punta")
            fases.append(Fase("Alejar" + n, qs))
            qs = self.girar(qs[-1], -signo * self.uso_giro, "deshacer el giro", punta_l=punta, eje_l=eje)
            fases.append(Fase("Deshacer el giro" + n, qs))
            q = qs[-1]
            if i < self.uso_veces - 1:
                qs = self.recta(q, punta, cerca, "acercar la punta")
                fases.append(Fase("Acercar la punta", qs))
                q = qs[-1]
        fases.append(Fase("Retirarse del punto de uso", self.recta(q, punta, previa, "retirarse")))
        return fases

    # ── plan completo ──
    @_cronometrado("caminos")
    def _combinar(self, q0, sitios, mano_vuelta=None):
        """sitios: [(nombre del tramo para llegar, [(q_llegada, q_salida, datos, inclinación)])
        [, (postura de la mano, carga) en ese tramo]]. mano_vuelta: lo mismo para la vuelta.
        Prueba combinaciones (una opción por sitio) hasta que todos los tramos entre ellos y la
        vuelta a q0 están libres. Primero sin rodeos (rápido) y, si no hay, permitiéndolos.
        Devuelve ([opción elegida por sitio], [tramo para llegar a cada sitio], tramo de vuelta)."""
        fallos = Counter()
        for rodeo in (False, True):
            if rodeo and not self.rodeo:
                break
            self._permitir_rodeo = rodeo
            cache = {}

            def tramo(qa, qb, nombre, mano=None):
                clave = (qa.tobytes(), qb.tobytes(), nombre)
                if clave not in cache:
                    try:
                        with self.con_mano(*(mano or (None, None))):
                            cache[clave] = self.conectar(qa, qb, q0, nombre)
                    except ErrorPlan as e:
                        cache[clave] = e
                r = cache[clave]
                if isinstance(r, ErrorPlan):
                    fallos[str(r)] += 1
                    return None
                return r

            soluciones = []
            # con cuRobo (GPU) cada tramo cuesta milisegundos: se buscan varios planes completos y se
            # elige el mejor (longitud y lo no visto); sin él, el primero (comparar en CPU es lento)
            n_max = max(1, self.alternativas_gpu if self.curobo is not None else
                        (self.alternativas if self._visto is not None else 1))
            t_lim = time.monotonic() + 8.0                  # s como mucho buscando alternativas

            def buscar(k, q_actual, elegidas, tramos):
                if len(soluciones) >= n_max or (soluciones and time.monotonic() > t_lim):
                    return
                if k == len(sitios):
                    vuelta = tramo(q_actual, q0, "volver al inicio", mano_vuelta)
                    if vuelta is not None:
                        soluciones.append((elegidas, tramos, vuelta))
                    return
                nombre, opciones = sitios[k][:2]
                mano = sitios[k][2] if len(sitios[k]) > 2 else None
                # con cuRobo: primero UNA llamada a la GPU con todas las opciones del sitio a la vez
                # (goalset): elige la mejor y su camino; esa opción se prueba la primera
                g = self._goalset(q_actual, opciones, nombre, mano) if not soluciones else None
                if g is not None:
                    idx, qs_g = g
                    cache[(q_actual.tobytes(), np.asarray(opciones[idx][0], float).tobytes(), nombre)] = qs_g
                    opciones = [opciones[idx]] + [o for i_, o in enumerate(opciones) if i_ != idx]
                for op in opciones:
                    if len(soluciones) >= n_max:
                        return
                    ir = tramo(q_actual, op[0], nombre, mano)
                    if ir is None:
                        continue
                    buscar(k + 1, op[1], elegidas + [op], tramos + [ir])
            buscar(0, q0, [], [])
            self._permitir_rodeo = False
            if soluciones:
                # de los planes completos encontrados, el de menor coste (longitud y lo no visto);
                # sin «lo visto» se queda con el primero, como antes
                if len(soluciones) == 1:
                    return soluciones[0]
                return min(soluciones, key=lambda r_: sum(self.coste_tramo(t) for t in r_[1] + [r_[2]]))
        motivo = fallos.most_common(1)[0][0] if fallos else "?"
        raise ErrorPlan(f"sé llegar a cada sitio, pero no encuentro cómo ir de uno a otro: {motivo}")

    def _empezar(self, q0):
        q0 = np.asarray(q0, float)
        if self._plan_empezado:                          # ¿le sirvió cuRobo al plan anterior?
            if self._curobo_inutil:
                self.planes_curobo_inutiles += 1
            elif self.tramos_curobo:
                self.planes_curobo_inutiles = 0
        self._plan_empezado, self._curobo_inutil = True, False
        self.curobo_intentos = self.curobo_fallos_plan = 0
        self.tiempos = Counter()
        self.inclinaciones, self.rodeos, self.tramos_por_alto = [], 0, 0
        self.tramos_curobo, self.curobo_rechazos, self.goalsets_curobo = 0, 0, 0
        self._choques = []
        self.avisos = list(self._avisos_apoyo)           # los de apoyar() (antes se perdían aquí)
        self._reactivar_gpu()
        self._rodeo_resto = self.rodeo_total_s
        self._mano_pts, self._carga = self._mano_pts0, None
        # donde está ahora el robot no puede haber nada: si quedan cubos ahí (el brazo visto con
        # retraso o con la calibración algo desajustada), son el propio brazo
        if len(self._C):
            marcos = self.c.fk_marcos(q0)
            # la mano, con los puntos de sus mallas si los hay (dedos a 0 y en cada postura del plan), como
            # el brazo: sus cápsulas ajustadas envuelven TODAS las posturas de la Orca y, con margen_propio encima, se
            # llevaban por delante lo que hubiera al lado de la mano (hasta ~18 cm)
            mallas = list(self._brazo_pts)
            if self._mano_pts0 is not None:
                mallas += [(5, self._nube_postura(k), "la mano") for k in (None, *self._posturas)]
            caps = [c for c in self.modelo.capsulas(q0, marcos)
                    if not (c.nombre == "mano" and self._mano_pts0 is not None)]
            A = np.array([c.a for c in caps]); B = np.array([c.b for c in caps])
            R = np.array([c.r for c in caps]) + self.margen_propio
            lejos = np.ones(len(self._C), bool)
            for a, b, rr in zip(A, B, R):
                ab = b - a
                t = np.clip((self._C - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)
                lejos &= np.linalg.norm(self._C - (a + t[:, None] * ab), axis=1) > rr
            if mallas:
                from scipy.spatial import cKDTree
                M = np.vstack([P @ marcos[k][:3, :3].T + marcos[k][:3, 3] for k, P, _ in mallas])
                d, _ = cKDTree(M).query(self._C, distance_upper_bound=self.margen_propio + 0.5 * self._res)
                lejos &= ~np.isfinite(d)
            self.quitados_propios = int((~lejos).sum())
            self._C = self._C[lejos]
        self.zonas_apoyo(())
        if self._superficies:
            # una mesa del mapa bajo la que está AHORA el robot no puede ser maciza ahí (o está mal
            # medida, o es un estante con hueco debajo): no se usa como suelo en este plan
            P = self._puntos_robot(q0)
            quedan = []
            for z_m, poli in self._superficies:
                from skill_shield.autonomo.tsdf import dentro_poligono
                en = dentro_poligono(poli, P[:, :2])
                debajo = en & (P[:, 2] < z_m + self.margen_suave) & (P[:, 2] > z_m - self.grosor_suelo_zona)
                if debajo.any():
                    print(f"ℹ️  Tarea: el robot está ahora debajo de la mesa a z={z_m:.2f} m del mapa: no la uso de suelo.")
                else:
                    quedan.append((z_m, poli))
            if len(quedan) != len(self._superficies):
                self._superficies = quedan
                self.zonas_apoyo(())
        if self.huecos_desde_inicio:
            self.choque.fijar_inicio(q0)
        m = self.motivo(q0)
        if m:
            raise ErrorPlan(f"la postura actual del robot no pasa las comprobaciones: {m}")
        return q0

    # ── la GPU: un fallo ya no la apaga para toda la sesión ──
    def _reactivar_gpu(self):
        """Al empezar cada plan: si cuRobo o la comprobación en lote se pausaron por un fallo, se vuelven a
        probar (hasta gpu_fallos_max fallos; después se quedan apagados y la web lo dice)."""
        if getattr(self, "_curobo_no_disponible", None):
            self.avisos.append(f"cuRobo no disponible ({self._curobo_no_disponible}): planifico en la CPU")
        if self.curobo is None and self._curobo_pausado is not None:
            if self.planes_curobo_inutiles >= self.curobo_inutiles_max:
                self.avisos.append(f"cuRobo apagado: en los últimos {self.planes_curobo_inutiles} planes no resolvió "
                                   "ningún tramo (planifico en la CPU)")
            elif self.curobo_fallos < self.gpu_fallos_max:
                self.curobo, self._curobo_pausado = self._curobo_pausado, None
            else:
                self.avisos.append(f"cuRobo apagado tras {self.curobo_fallos} fallos (planifico en la CPU)")
        if self._lote_torch is None and self._lote_pausado is not None:
            if self.lote_fallos < self.gpu_fallos_max:
                (self._lote_torch, self._lote_dev), self._lote_pausado = self._lote_pausado, None
            else:
                self.avisos.append(f"comprobación en la GPU apagada tras {self.lote_fallos} fallos (va en la CPU)")

    def _curobo_no_sirve(self):
        """cuRobo no ha dado un tramo bueno. Si en este plan aún no ha dado NINGUNO tras
        curobo_fallos_max_plan intentos, se aparta para el resto del plan (sin contarlo como fallo de la GPU: en el
        siguiente plan se vuelve a probar, salvo que pase curobo_inutiles_max planes seguidos)."""
        self.curobo_fallos_plan += 1
        if self.curobo is not None and self.tramos_curobo == 0 and self.curobo_fallos_plan >= self.curobo_fallos_max_plan:
            self._curobo_pausado, self.curobo = self.curobo, None
            self._curobo_inutil = True
            txt = (f"cuRobo no resolvió ningún tramo en {self.curobo_fallos_plan} intentos "
                   f"({self.tiempos.get('curobo', 0.0):.1f} s): el resto del plan va con el planificador propio")
            print(f"⚠️  Tarea: {txt}.")
            self.avisos.append(txt)

    def resumen_tiempos(self):
        """Para el registro y la terminal: segundos por parte del plan y lo que ha hecho cuRobo."""
        return dict(tiempos={k: round(float(v), 2) for k, v in self.tiempos.items() if v >= 0.005},
                    curobo_intentos=int(self.curobo_intentos), curobo_fallos=int(self.curobo_fallos_plan),
                    curobo_apartado=bool(self._curobo_inutil))

    def _pausar_curobo(self, e):
        self.curobo_fallos += 1
        self._curobo_pausado, self.curobo = self.curobo, None
        txt = f"cuRobo falló ({e}): este plan va con el planificador propio"
        print(f"⚠️  Tarea: {txt} (fallo {self.curobo_fallos}/{self.gpu_fallos_max}).")
        self.avisos.append(txt)

    def _puntos_robot(self, q, marcos=None):
        """Puntos (mundo) de la mano y del brazo en la postura q (para ver qué tapa a la cámara)."""
        marcos = self.c.fk_marcos(np.asarray(q, float)) if marcos is None else marcos
        Tb = marcos[5]
        P = [] if self._mano_pts0 is None else [self._mano_pts0 @ Tb[:3, :3].T + Tb[:3, 3]]
        for marco, pts, _ in self._brazo_pts:
            P.append(pts @ marcos[marco][:3, :3].T + marcos[marco][:3, 3])
        for cap in self.modelo.capsulas(q, marcos):
            # la mano ya va con sus mallas: el eje de su envolvente (todas las posturas) no es la mano
            if cap.nombre != "base" and not (cap.nombre == "mano" and self._mano_pts0 is not None):
                P.append(cap.a + np.linspace(0.0, 1.0, 8)[:, None] * (cap.b - cap.a))
        return np.vstack(P) if P else np.zeros((0, 3))

    def tapa_la_vista(self, q, c, radio=None):
        """¿El robot en la postura q está entre la cámara y la zona del objetivo (centro c,
        radio)? Entonces la cámara no ve la mesa alrededor del objetivo y el mapa tiene un hueco."""
        if self.T_cam is None:
            return False
        radio = self.mirar_radio if radio is None else float(radio)
        cam, c = self.T_cam[:3, 3], np.asarray(c, float)
        w = c - cam
        L = float(np.linalg.norm(w))
        if L < 1e-6:
            return False
        u = w / L
        V = self._puntos_robot(q) - cam
        a = V @ u
        perp = np.linalg.norm(V - a[:, None] * u, axis=1)
        delante = (a > 0.10) & (a < L - 0.5 * radio)
        return bool(np.any(delante & (perp < radio * a / L)))

    def plan_mirar(self, q0, c):
        """Si el brazo le tapa a la cámara el objetivo (centro c), un plan para apartarse a una
        postura desde la que se ve (AUTONOMO_TAREA_POSTURA_MIRAR_DEG o, si no hay, la primera que
        sirva moviendo la mano de lado, hacia la cámara o hacia arriba) y quedarse quieto mirando
        AUTONOMO_TAREA_MIRAR_S. None si no tapa (o si no encuentra adónde apartarse: se avisa)."""
        q0 = self._empezar(q0)
        c = np.asarray(c, float)
        if not self.tapa_la_vista(q0, c):
            return None
        qs = None
        if self.postura_mirar is not None:
            try:
                qs = self.conectar(q0, self.postura_mirar, None, "apartarse para mirar")
                if self.tapa_la_vista(qs[-1], c):
                    print("⚠️  Tarea: desde AUTONOMO_TAREA_POSTURA_MIRAR_DEG el brazo también tapa el objetivo.")
                    qs = None
            except ErrorPlan as e:
                print(f"⚠️  Tarea: no puedo ir a AUTONOMO_TAREA_POSTURA_MIRAR_DEG ({e}).")
        if qs is None:
            p = self._palma(q0)
            w = c - self.T_cam[:3, 3]
            hor = _unit(np.array([w[0], w[1], 0.0]))
            lado = np.cross(hor, [0.0, 0.0, 1.0])
            diag = [_unit(lado - hor), _unit(-lado - hor)]
            for k in (0.15, 0.25, 0.35, 0.45):
                for d in (lado, -lado, -hor, *diag, np.zeros(3)):
                    dest = p + d * k + np.array([0.0, 0.0, 0.08 + (k if not d.any() else 0.0)])
                    try:
                        cand = self.recta(q0, OFFSET_PALMA_ORCA, dest, "apartarse para mirar")
                    except ErrorPlan:
                        continue
                    if not self.tapa_la_vista(cand[-1], c):
                        qs = cand
                        break
                if qs is not None:
                    break
        if qs is None:
            print("⚠️  Tarea: el brazo tapa el objetivo a la cámara y no encuentro adónde apartarlo: "
                  "planifico con el mapa que hay.")
            return None
        plan = Plan(q0, [Fase("Apartarse para que la cámara vea la mesa", qs),
                         Fase("Mirar la mesa", dur=self.mirar_s)], nombre="apartarse para mirar")
        plan.replanificar = True
        return plan

    def plan_mirar_muneca(self, q0, c, T_brida_cam, dist=0.32, radio=0.04, dur=1.5,
                          elevaciones_deg=(60.0, 45.0, 75.0, 35.0), n_azimut=10, n_giro=8, tapada_max=0.2):
        """La cámara de la MUÑECA (en la brida intermedia; T_brida_cam: su pose en el marco de wrist3) mirando de
        cerca el objetivo (centro c, radio) antes de cogerlo: un plan para llevarla a 'dist' m de él, mirándolo desde
        arriba e inclinada (de elevaciones_deg, por orden de preferencia) y desde el lado del robot, y quedarse
        quieta 'dur' s (mide solo con el brazo quieto). Al acabar, la tarea vuelve a planificar con lo que ha medido
        la A (plan.replanificar). Se elige la postura que menos mueve el brazo desde q0 en la que la propia mano no le
        tapa el objetivo a la cámara, sin choques y con un camino libre hasta ella.
        None si no hay ninguna (se planifica con la medida de la cabeza)."""
        q0 = self._empezar(q0)
        c = np.asarray(c, float)
        Tbc = np.asarray(T_brida_cam, float)
        m0 = self.c.fk_marcos(q0)
        T_mm_cam = np.linalg.inv(np.linalg.inv(m0[5]) @ m0[6]) @ Tbc      # cámara en el marco de mano_mount
        T_cam_mm = np.linalg.inv(T_mm_cam)
        h = c - np.asarray(m0[0][:3, 3], float)                            # del hombro al objetivo
        az0 = math.atan2(-h[1], -h[0])                                     # desde el objetivo, hacia el robot
        poses, meta = [], []
        for k_e, elev in enumerate(elevaciones_deg):
            e = math.radians(float(elev))
            for k_a in range(int(n_azimut)):
                az = az0 + math.radians(-80.0 + 160.0 * k_a / max(int(n_azimut) - 1, 1))
                u = np.array([math.cos(e) * math.cos(az), math.cos(e) * math.sin(az), math.sin(e)])
                zc = -u                                                     # eje óptico, hacia el objetivo
                x0 = _unit(np.cross(zc, [0.0, 0.0, 1.0]))
                y0 = np.cross(zc, x0)
                for k_g in range(int(n_giro)):
                    g = 2.0 * math.pi * k_g / int(n_giro)
                    xc = math.cos(g) * x0 + math.sin(g) * y0
                    T_w_cam = np.eye(4)
                    T_w_cam[:3, :3] = np.column_stack([xc, np.cross(zc, xc), zc])
                    T_w_cam[:3, 3] = c + float(dist) * u
                    poses.append(T_w_cam @ T_cam_mm)
                    meta.append((k_e, T_w_cam))
        sols = self.ik_lote(poses, q0, n=1)
        cands = []
        for (k_e, T_w_cam), ss in zip(meta, sols):
            for q in ss:
                coste = float(np.max(np.abs(np.asarray(q) - q0))) + 0.15 * k_e
                cands.append((coste, np.asarray(q, float), T_w_cam))
        if not cands:
            print(f"📷 Tarea: no encuentro desde dónde mirarlo con la cámara de la muñeca (a {dist * 100:.0f} cm, "
                  "sin choques): planifico con la medida de la cámara de cabeza.")
            return None
        cands.sort(key=lambda x: x[0])
        for _, q, T_w_cam in cands[:12]:
            try:
                f = self.fraccion_tapada(q, c, radio, T_cam=T_w_cam)
            except Exception:
                f = None
            if f is not None and f > tapada_max:
                continue                                                    # los dedos le tapan el objetivo
            try:
                qs = self.conectar(q0, q, None, "ir a mirar con la cámara de la muñeca")
            except ErrorPlan:
                continue
            plan = Plan(q0, [Fase("Ir a mirar con la cámara de la muñeca", qs),
                             Fase("Mirar con la cámara de la muñeca", dur=float(dur))],
                        nombre="mirar con la cámara de la muñeca")
            plan.replanificar = True
            plan.mirar_muneca = dict(c=c.tolist(), T_mundo_cam=T_w_cam.tolist())
            return plan
        print("📷 Tarea: desde las posturas en las que la cámara de la muñeca lo vería, o los dedos se lo tapan o no "
              "hay camino libre: planifico con la medida de la cámara de cabeza.")
        return None

    def _aviso_lejos(self, p, accion="acércala"):
        """Si el sitio está lejos (del hombro o de la cámara), lo dice: suele ser la causa."""
        avisos = []
        m = self.c.fk_marcos(np.zeros(6))
        d_h = float(np.linalg.norm(np.asarray(p) - m[1][:3, 3]))
        d_b = float(np.linalg.norm(np.asarray(p) - m[0][:3, 3]))
        if d_h > self.lejos_hombro:
            donde = f"está a {d_h:.2f} m del hombro (eje del J2; {d_b:.2f} m desde la base del brazo)"
            if d_h < self.alcance_palma:
                avisos.append(donde + ", al límite del alcance (con el brazo casi estirado la muñeca apenas "
                              "puede girar)")
            else:
                avisos.append(donde + f", FUERA DEL ALCANCE: la palma llega como mucho a {self.alcance_palma:.2f} m "
                              f"del centro del hombro con el brazo estirado del todo (las puntas de los dedos, "
                              f"{self.alcance_palma + 0.12:.2f} m)")
        if self.T_cam is not None:
            d_c = float(np.linalg.norm(np.asarray(p) - self.T_cam[:3, 3]))
            if d_c > self.lejos_camara:
                avisos.append(f"está a {d_c:.2f} m de la cámara, donde la profundidad tiene ruido de varios cm")
        return (" · OJO: " + " y ".join(avisos) + f": {accion}") if avisos else ""

    def _con_aviso(self, texto, p, accion="acércala"):
        """El error con el aviso de distancia; si está fuera del alcance, eso lo primero (es la causa)."""
        a = self._aviso_lejos(p, accion)
        if "FUERA DEL ALCANCE" in a:
            return ErrorPlan(a[len(" · OJO: "):] + " · (detalle: " + str(texto) + ")")
        return ErrorPlan(str(texto) + a)

    def poner_visto(self, visto):
        """Qué cubos ha visto la cámara: dict(res, origen, n, conocido) (mapa.desempaquetar_visto)
        o None (entonces no hay coste por lo desconocido)."""
        self._visto = visto if visto and visto.get("conocido") is not None else None
        # las mesas que ha encontrado el mapa (planos): suelo para mano y brazo, como la medida
        self._superficies_vivas = [(float(z), np.asarray(p, float)) for z, p in ((visto or {}).get("superficies") or [])
                                   if len(p) >= 3]
        self._superficies = self._superficies_vivas + list(self._tapas_fijas)    # + las tapas fijas
        self.zonas_apoyo(self._zonas_actuales)

    def desconocido(self, qs, cada=3):
        """Fracción (0-1) de los puntos del robot que, a lo largo de qs, caen en cubos que la cámara
        no ha visto. Lo de fuera de la rejilla no cuenta (no se sabe ni se puede saber)."""
        v = self._visto
        if v is None or qs is None or len(qs) == 0:
            return 0.0
        n_dentro = n_desc = 0
        o, res, N, K = np.asarray(v["origen"], float), float(v["res"]), np.asarray(v["n"]), v["conocido"]
        for q in list(qs[::cada]) + [qs[-1]]:
            P, _ = self._puntos_holgura(q)
            idx = np.floor((P - o) / res).astype(int)
            ok = np.all((idx >= 0) & (idx < N), axis=1)
            n_dentro += int(ok.sum())
            n_desc += int((~K[idx[ok, 0], idx[ok, 1], idx[ok, 2]]).sum())
        return n_desc / n_dentro if n_dentro else 0.0

    def coste_tramo(self, qs):
        """Longitud del tramo (rad, el joint que más se mueve en cada paso) × (1 + peso · desconocido)."""
        if qs is None or len(qs) < 2:
            return 0.0
        L = float(np.sum(np.max(np.abs(np.diff(qs, axis=0)), axis=1)))
        return L * (1.0 + self.peso_desconocido * self.desconocido(qs))

    def fraccion_tapada(self, q, c, r, n=9, T_cam=None):
        """Qué parte de la pelota (centro c, radio r) tapa el propio robot, en la postura q, a la
        cámara de cabeza (o a la cámara T_cam, la A): 0 = se ve entera, 1 = no se ve nada. None si no hay
        calibración.
        Con la cámara detrás del robot, al pararse encima de la pelota el ANTEBRAZO suele quedar justo entre
        la cámara y la pelota: lo que «ve» entonces el detector (el borde que asoma, con la profundidad del
        brazo mezclada) no es la pelota, y no hay que fiarse de esa medida."""
        T_cam = self.T_cam if T_cam is None else T_cam
        if T_cam is None:
            return None
        o = np.asarray(T_cam, float)[:3, 3]
        c = np.asarray(c, float)
        v = c - o
        dist = float(np.linalg.norm(v))
        if dist <= float(r) + 1e-6:
            return None
        v /= dist
        u, w = _base_perp(v)
        g = np.linspace(-1.0, 1.0, int(n))
        X, Y = np.meshgrid(g, g)
        k = X ** 2 + Y ** 2 <= 1.0
        # el disco de la pelota que ve la cámara, a la altura de su cara delantera
        F = c + float(r) * (X[k][:, None] * u + Y[k][:, None] * w) - float(r) * v
        D = F - o                                         # rayos cámara → pelota (N x 3)
        L2 = np.einsum("ij,ij->i", D, D)
        q = np.asarray(q, float)
        marcos = self.c.fk_marcos(q)
        tapado = np.zeros(len(F), bool)

        def tapan(A, radio):
            """¿Qué rayos pasan a menos de radio de algún punto de A (M x 3)? Lo que está a menos de 3 cm de la
            cámara no cuenta: es la propia cámara (la de la muñeca va en la mano y su cara de cristal está en el
            origen de los rayos: si no, se «tapaba» siempre a sí misma)."""
            t = np.clip(np.einsum("mk,nk->nm", A - o, D) / L2[:, None], 0.0, 1.0)    # punto más cercano del rayo
            d = np.linalg.norm(o + t[..., None] * D[:, None, :] - A[None], axis=-1)
            lejos = t * np.sqrt(L2)[:, None] > 0.03
            return ((d < np.asarray(radio, float)) & lejos).any(axis=1)
        # la mano, con los puntos de sus mallas (bolitas de RADIO_PUNTO_MANO): sus cápsulas ajustadas envuelven
        # TODAS sus posturas y, al pararse encima a afinar, la pelota quedaba DENTRO de la envolvente («tapada» del
        # todo siempre: no se afinaba nunca con la cámara)
        mano = self._mano_pts
        if mano is not None and len(mano):
            tapado |= tapan(mano @ marcos[5][:3, :3].T + marcos[5][:3, 3], RADIO_PUNTO_MANO)
        for cap in self.modelo.capsulas(q, marcos):
            if cap.nombre == "base" or (cap.nombre == "mano" and mano is not None):
                continue
            m = max(2, int(math.ceil(np.linalg.norm(cap.b - cap.a) / 0.01)) + 1)
            tapado |= tapan(cap.a + np.linspace(0.0, 1.0, m)[:, None] * (cap.b - cap.a), cap.r)
        return float(tapado.mean())

    def _recta_lenta(self, f, llegada):
        """Tramo recto: a vel_cart de la palma y, si es una llegada, a vel_lenta en los últimos lento_m."""
        f.vel_cart = self.vel_cart
        if llegada:
            f.lento_m, f.vel_lenta = self.lento_m, self.vel_lenta

    # ── solo hasta la postura de AGARRE (modo GRABACION · agarre aprendido) ──
    def planificar_previa(self, q0, det):
        """Lleva la mano a la postura de agarre del objeto `det` (una entrada de la lista de la
        cámara: T_mundo, tipo, diametro_m/caja) —la MISMA a la que llega la Tarea justo antes de
        bajar a cogerlo— y se para ahí. Es donde empieza una demo del modo GRABACION (y, más
        adelante, el agarre aprendido). Pelota: encima (o inclinada), con la bajada comprobada,
        de cualquiera de las formas de cogerla. Herramienta: delante, a AUTONOMO_TAREA_DIST_PREVIA.
        Plan: [Abrir la mano, Ir encima de la pelota / Ir a la herramienta]."""
        T = np.asarray(det["T_mundo"], float)
        if det.get("tipo") == "pelota":
            caja = det.get("caja")
            diam = float(det.get("diametro_m") or (2.0 * float(caja[0]) if caja else 0.07))
            return self._previa_pelota(q0, T, diam, det.get("apoyo_z"), det.get("apoyo_poligono"),
                                       det.get("T_mundo_cam"))
        q0 = self._empezar(q0)
        ops = [(q, q, qs, inc) for q, qs, inc in self.opciones_palma(T, q0, "la herramienta")]
        (h,), (ir,), _vuelta = self._combinar(q0, [("ir a la herramienta", ops)])
        self.inclinaciones = [h[3]]
        return Plan(q0, [Fase("Abrir la mano", mano="abierta"), Fase("Ir a la herramienta", ir)],
                    nombre="llevar la mano a la herramienta")

    def valida(self, fase, q):
        """motivo(q) con la mano como estaba en ese tramo del plan (para comprobar un plan hecho)."""
        with self.con_mano(*fase.mano_chk):
            return self.motivo(q)

    def plan_volver(self, q_actual, q_inicio):
        self.avisos = []
        self._reactivar_gpu()
        if self.huecos_desde_inicio:
            self.choque.fijar_inicio(np.asarray(q_actual, float))
        self._rodeo_resto, self._permitir_rodeo, self.rodeos = self.rodeo_total_s, True, 0
        try:
            with self.con_limites_herramienta():         # (puede venir de una postura de herramienta, J4-J6 libres)
                qs = self.conectar(np.asarray(q_actual, float), np.asarray(q_inicio, float), None, "volver")
        finally:
            self._permitir_rodeo = False
        return Plan(q_actual, [Fase("Volver al inicio", qs)], nombre="volver al inicio")




def _envolvente(P2, res):
    """Triangulación (scipy Delaunay) de la envolvente convexa de los puntos 2D P2, un poco
    ampliada (medio cubo), o None si no hay bastantes."""
    P2 = np.asarray(P2, float).reshape(-1, 2)
    if len(P2) < 3:
        return None
    from scipy.spatial import Delaunay
    m = P2.mean(0)
    v = P2 - m
    n = np.linalg.norm(v, axis=1, keepdims=True)
    P2 = P2 + v / np.maximum(n, 1e-9) * (0.5 * res)
    try:
        return Delaunay(P2)
    except Exception:                                   # todos en línea
        return None


def _acepta(f, nombre):
    """¿La función f acepta el argumento 'nombre'? (planificadores de prueba con firmas antiguas)"""
    import inspect
    try:
        return nombre in inspect.signature(f).parameters
    except (TypeError, ValueError):
        return False


def _postura_cfg(cfg, clave, defecto):
    v = cfg.get(clave)
    return {int(k): float(x) for k, x in (v if v is not None else defecto).items()}
