#!/usr/bin/env python3
"""
OrcaHardwareWrapper — Skill Shield Nivel 6
============================================
Puente entre el array motor-ordenado de Skill_Shield y la API de OrcaHand v2.

Skill_Shield construye hardware_target[] en ORDEN DE MOTOR (índice = motor_id - 1):
  [0]=Motor1=wrist  [1]=Motor2=index_pip  [2]=Motor3=index_mcp  [3]=Motor4=index_abd
  [4]=Motor5=middle_abd  [5]=Motor6=ring_abd  [6]=Motor7=ring_mcp  [7]=Motor8=ring_pip
  [8]=Motor9=middle_pip  [9]=Motor10=middle_mcp  [10]=Motor11=pinky_pip
  [11]=Motor12=pinky_mcp  [12]=Motor13=pinky_abd  [13]=Motor14=thumb_abd
  [14]=Motor15=thumb_mcp  [15]=Motor16=thumb_dip  [16]=Motor17=thumb_cmc

Todos los valores llegan en RADIANES y en la CONVENCIÓN DEL SIMULADOR (MJCF).
OrcaHand espera GRADOS en SU convención → la traducción se hace aquí (ver abajo).
Las inversiones de MOTOR (signos negativos en joint_to_motor_map) las sigue gestionando
el SDK; lo que se corrige aquí es otra cosa: el SENTIDO DEL ÁNGULO de cada articulación.

TRADUCCIÓN SIM → MANO REAL (revisada tras la prueba en la mano)
----------------------------------------------------------------------
  1) SENTIDO DE LAS ABDUCCIONES. En el MJCF, ángulo + mueve la yema HACIA EL PULGAR (los
     cuatro dedos, comprobado con la cinemática del propio MJCF). orca_core declara lo
     contrario para la OrcaHand de referencia, pero la prueba en TU mano demostró que va
     como el simulador: invertirlas las dejaba al revés. Por defecto ya NO se invierte
     nada. ORCA_HW_SIGNOS permite invertir articulaciones sueltas si algún día hace falta.

  2) RECORRIDO COMPLETO EN LA MANO REAL (solo FLEXIONES: mcp/pip de los dedos, mcp/dip
     del pulgar). El SDK convierte grados en posición de motor con los topes que grabó al
     calibrar, y los graba con el par QUITADO (el tendón ya se ha relajado), así que
     mandar justo el ROM deja el dedo algo antes del tope. Ahora cada flexión pasa por un
     tramo lineal por partes:
         "abierto" del sim  → el mismo ángulo, ORCA_HW_APERTURA_EXTRA_DEG (5°) más estirado
                              (solo los 4 dedos; el pulgar va igual que el sim: las pinzas
                              lo usan casi recto y 5° de más separarían las yemas)
         zona central       → mismo ángulo que el sim       (ORCA_HW_TRAMO_FIEL, 25-60 %)
         "cerrado" del sim  → tope de FLEXIÓN + sobrecarrera (ORCA_HW_CIERRE_COMPLETO)
     "Abierto"/"cerrado" del sim salen de MANUS_RANGO_ROBOT (guante) o de LIMITES_CTRL
     (cámara). La sobrecarrera manda unos grados MÁS ALLÁ del tope: en modo
     current_based_position el motor empuja como mucho con max_current (como al calibrar).
     Nunca se aplica a la muñeca (modo multivuelta, sin límite de corriente).
     Al abrir NO se va al tope de extensión: en esta mano ese tope está HIPEREXTENDIDO
     (mcp −25°, pip −15°, igual que en el MJCF) y el dedo quedaría doblado hacia atrás.
     El dedo recto del sim (mcp −4°…−8°, ver MANUS_RANGO_ROBOT) ya es recto en la mano
     real; los 5° de más compensan el tendón relajado de la calibración.
     ORCA_HW_APERTURA_COMPLETA = True recupera "abierto → tope de extensión".

  2b) ROM DEL SDK ≠ RANGO DEL MODELO: al conectar se comparan los joint_roms del
     config.yaml del SDK con los rangos del MJCF. En el config.yaml de la v2,
     index_abd = [−30, 25] mientras que el MJCF (y tu mano, que va en su mismo sentido)
     usan [−25, 30]: con el mismo recorrido de 55°, el índice queda 5° desplazado hacia el
     pulgar. Se avisa y se dice cómo corregirlo (cambiar el ROM; sin recalibrar).

  3) SEGUIMIENTO: cada ORCA_HW_SEGUIMIENTO_CADA_S se lee la mano (posición + corriente)
     y se avisa de las articulaciones que no llegan a lo pedido, diciendo si es por
     corriente (sube max_current en el config.yaml del SDK) o sin esfuerzo (tendón flojo
     o calibración desfasada → tension.py + calibrate.py del SDK).

  Parámetros opcionales (config.py); si no están, se usan estos valores:
      ORCA_HW_SIGNOS                 = {}           # p. ej. {"index_abd": -1} invierte una
      ORCA_HW_CIERRE_COMPLETO        = True
      ORCA_HW_APERTURA_EXTRA_DEG     = 5.0          # dedo recto del sim → 5° más estirado (no el pulgar)
      ORCA_HW_APERTURA_COMPLETA      = False        # True: abierto → tope de extensión
      ORCA_HW_TRAMO_FIEL             = (0.25, 0.60) # parte central sin estirar (fracción)
      ORCA_HW_CIERRE_SIM             = {}           # p. ej. {"thumb_dip": 1.50}  (rad)
      ORCA_HW_APERTURA_SIM           = {}           # p. ej. {"index_mcp": -0.07} (rad)
      ORCA_HW_SOBRECARRERA_DEG       = 4.0          # más allá del tope de FLEXIÓN
      ORCA_HW_SOBRECARRERA_EXT_DEG   = 0.0          # más allá del tope de EXTENSIÓN
      ORCA_HW_SEGUIMIENTO            = True
      ORCA_HW_SEGUIMIENTO_CADA_S     = 3.0
      ORCA_HW_SEGUIMIENTO_UMBRAL_DEG = 6.0

MANO FÍSICA SIN TROMPICONES — hilo de envío propio
------------------------------------------------------------
Antes, enviar_posiciones() escribía en el puerto serie DESDE el bucle de la cámara,
una vez por fotograma (~10-12 por segundo). Los Dynamixel llegaban a cada objetivo en
pocos ms y se PARABAN hasta el siguiente fotograma: tirón, parada, tirón... Es la misma
"escalera" que el PASO 7.1 (GeneradorSuave) ya quitó al brazo simulado, pero la mano
física seguía recibiéndola. El filtro exponencial que había aquí (ALPHA = 0.35) no lo
arreglaba: también se aplicaba una vez por fotograma, así que seguía habiendo
escalones, y encima añadía ~2 fotogramas de retraso.

Ahora:
  1) enviar_posiciones() NO toca el puerto serie: solo PUBLICA el objetivo y vuelve en
     microsegundos. El bucle de la cámara ya no espera nunca a la mano.
  2) Un hilo propio manda a ORCA_HW_HZ (50/s por defecto) un comando CONTINUO:
     reparte cada salto entre dos fotogramas (interpolación) y limita la velocidad y
     la aceleración de cada articulación, frenando a tiempo (perfil trapezoidal, el
     mismo algoritmo que GeneradorSuave). Los cambios de golpe (pinzas predefinidas,
     puño, bloqueo de muñeca) pasan a ser rampas.
  3) Mide cuánto tarda el SDK en cada envío y avisa si el puerto serie va lento.

La interfaz NO cambia: conectar(), enviar_posiciones(array), desconectar() y el
atributo .conectado. Nuevo: estado_real() para leer la mano (lo usa
diagnostico_mano_real.py).

SIN TIRONES AL CONECTAR / DESCONECTAR Y ORCA_CORE 0.14
---------------------------------------------------------------
  · Conectar: init_joints(move_to_neutral=False). Antes iba a la neutra en 0,5 s y (orca_core
    viejo) en modo POSITION, sin límite de corriente, con tres cortes de par; y al volver a
    current_based_position el Dynamixel resetea Goal Current a Current Limit: la mano iba sin
    el max_current del config.yaml (probable causa de las sobrecargas del motor 15). Ahora la
    mano se queda donde está, se reescribe max_current y el primer movimiento va despacio
    (ORCA_HW_ARRANQUE_S / ORCA_HW_VEL_LENTA / ORCA_HW_ACEL_LENTA).
  · Desconectar: a la neutra por el propio hilo, despacio, y luego se quita el par (antes:
    set_neutral_position en 0,12 s).
  · thumb_mcp (motor 15) sin sobrecarrera por defecto (ORCA_HW_SOBRECARRERA_JOINT).
  · Funciona con el orca_core viejo y con el 0.14: config.yaml y calibration.yaml de la mano en
    orca_mano/ (fuera del SDK; los copia actualizar_orca_core.sh), calibración pasada siempre
    con calibration_path (crear_orcahand), lectura de corrientes con la API nueva o la vieja y,
    con 0.14, poll_faults() cada ORCA_HW_FALLOS_CADA_S (ya no reinicia solo los motores).
"""

import inspect
import math
import os
import sys
import threading
import time
import traceback

import numpy as np

# ── Ruta al SDK de OrcaHand ───────────────────────────────────────────────────
# Raíz del repo (este archivo está en skill_shield/hardware/): ahí están orca_core-main/ y orca_mano/
_RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_ORCA_CORE_PATH = os.path.join(_RAIZ, "orca_core-main")
if _ORCA_CORE_PATH not in sys.path:
    sys.path.insert(0, _ORCA_CORE_PATH)

# config.yaml + calibration.yaml de TU mano. Desde el 20-nov viven FUERA del SDK, en orca_mano/,
# para poder cambiar de versión de orca_core sin perderlos (actualizar_orca_core.sh los copia
# ahí). Si orca_mano/ aún no existe, se usan los de dentro del orca_core viejo (como antes).
_MANO_DIR = os.path.join(_RAIZ, "orca_mano")
_CONFIG_SDK_VIEJO = os.path.join(
    _ORCA_CORE_PATH, "orca_core", "models", "v2", "orcahand_right", "config.yaml"
)
_CONFIG_PATH = (os.path.join(_MANO_DIR, "config.yaml")
                if os.path.isfile(os.path.join(_MANO_DIR, "config.yaml")) else _CONFIG_SDK_VIEJO)


def ruta_calibracion(config_path=None):
    """calibration.yaml que va con un config.yaml: el de su misma carpeta."""
    return os.path.join(os.path.dirname(os.path.abspath(config_path or _CONFIG_PATH)),
                        "calibration.yaml")


def crear_orcahand(clase=None, config_path=None):
    """OrcaHand con NUESTRO config.yaml y NUESTRO calibration.yaml, en cualquier versión de
    orca_core. La 0.14 ya no busca la calibración junto al config.yaml (la guardaría en
    ~/.orca/hands/… y, al no encontrarla, init_joints() recalibraría la mano entera), así que
    se le pasa siempre la ruta. Con la versión vieja es lo mismo que hacía por defecto."""
    if clase is None:
        from orca_core import OrcaHand as clase
    ruta = config_path or _CONFIG_PATH
    return clase(config_path=ruta, calibration_path=ruta_calibracion(ruta))

# ── Parámetros de fluidez: se leen de config.py; si no existen, estos valores ──
try:
    import config as _cfg
except Exception:          # p. ej. si se usa este archivo desde otro script/carpeta
    _cfg = None


def _param(nombre, defecto):
    return getattr(_cfg, nombre, defecto) if _cfg is not None else defecto


def _tramo(x, xs, ys):
    """Lineal por partes por los puntos (xs, ys), crecientes; fuera de ellos, pendiente 1.
    Con (xs, ys) cambiados de sitio es su inversa exacta."""
    if x <= xs[0]:
        return ys[0] + (x - xs[0])
    if x >= xs[-1]:
        return ys[-1] + (x - xs[-1])
    return float(np.interp(x, xs, ys))


def analizar_seguimiento(wrapper, estado, umbral_deg, solo=None):
    """
    estado = wrapper.estado_real() → líneas de texto con las articulaciones que no
    llegan a lo pedido (más de umbral_deg) y el motivo probable. [] si todo llega.
    La sobrecarrera no cuenta como error: por diseño el dedo no puede pasar del tope.
    """
    filas = []
    for j, (pedido, real, frac) in estado.items():
        if (solo is not None and j not in solo) or pedido is None or real is None:
            continue
        lo, hi = wrapper._rom.get(j, (-1e9, 1e9))
        objetivo = min(max(pedido, lo), hi)
        err = real - objetivo
        if abs(err) <= umbral_deg:
            continue
        base = f"{j:11s} pide {objetivo:6.1f}°  está en {real:6.1f}°  ({err:+5.1f}°)"
        if j == "wrist":
            motivo = "muñeca (modo multivuelta, sin límite de corriente): revisa su calibración"
        elif frac != frac:          # NaN
            motivo = "sin lectura de corriente"
        elif frac >= 0.85:
            motivo = (f"corriente {100 * frac:3.0f} % de max_current → LIMITADA POR CORRIENTE: "
                      f"algo la frena (piel, otro dedo, rozamiento) o max_current es bajo")
        else:
            motivo = (f"corriente {100 * frac:3.0f} % → no llega SIN apretar: tendón flojo, "
                      f"calibración desfasada o tope mecánico antes de lo esperado")
        filas.append(f"{base}  ·  {motivo}")
    return filas


class OrcaHardwareWrapper:
    """
    Recibe hardware_target[] (motor-indexado, radianes, convención del SIM) y lo manda
    a OrcaHand desde un hilo propio, como comando continuo y suave, traducido a la
    convención de orca_core (ver cabecera).
    """

    # Índice del array (= motor_id - 1) → nombre de joint OrcaHand
    # Derivado directamente de cómo Skill_Shield_Nivel_6.py construye hardware_target[]
    MOTOR_A_JOINT = {
        0:  "wrist",       # Motor 1  ← mu_pos["wrist"]
        1:  "index_pip",   # Motor 2  ← mu_pos["index_pip"]
        2:  "index_mcp",   # Motor 3  ← mu_pos["index_mcp"]
        3:  "index_abd",   # Motor 4  ← mu_pos["index_abd"]
        4:  "middle_abd",  # Motor 5  ← mu_pos["middle_abd"]
        5:  "ring_abd",    # Motor 6  ← mu_pos["ring_abd"]
        6:  "ring_mcp",    # Motor 7  ← mu_pos["ring_mcp"]
        7:  "ring_pip",    # Motor 8  ← mu_pos["ring_pip"]
        8:  "middle_pip",  # Motor 9  ← mu_pos["middle_pip"]
        9:  "middle_mcp",  # Motor 10 ← mu_pos["middle_mcp"]
        10: "pinky_pip",   # Motor 11 ← mu_pos["pinky_pip"]
        11: "pinky_mcp",   # Motor 12 ← mu_pos["pinky_mcp"]
        12: "pinky_abd",   # Motor 13 ← mu_pos["pinky_abd"]
        13: "thumb_abd",   # Motor 14 ← mu_pos["thumb_abd"]
        14: "thumb_mcp",   # Motor 15 ← mu_pos["thumb_mcp"]
        15: "thumb_dip",   # Motor 16 ← mu_pos["thumb_dip"]
        16: "thumb_cmc",   # Motor 17 ← mu_pos["thumb_cmc"]
    }

    # Índice de ctrl de la mano (los de config.LIMITES_CTRL) de cada joint
    JOINT_A_CTRL = {
        "wrist": 0, "pinky_abd": 1, "pinky_mcp": 2, "pinky_pip": 3,
        "ring_abd": 4, "ring_mcp": 5, "ring_pip": 6,
        "middle_abd": 7, "middle_mcp": 8, "middle_pip": 9,
        "index_abd": 10, "index_mcp": 11, "index_pip": 12,
        "thumb_cmc": 13, "thumb_abd": 14, "thumb_mcp": 15, "thumb_dip": 16,
    }

    # Flexiones (cierre de dedos y pulgar): las ÚNICAS con recorrido completo y sobrecarrera.
    # Nunca la muñeca (multi_turn_position, sin límite de corriente), ni las abducciones,
    # ni thumb_cmc / thumb_abd (esas ya usan el mismo rango en el sim y en el SDK).
    FLEXION = ("index_mcp", "index_pip", "middle_mcp", "middle_pip", "ring_mcp",
               "ring_pip", "pinky_mcp", "pinky_pip", "thumb_mcp", "thumb_dip")

    # Sentido del ángulo sim (MJCF) → orca_core. Ver cabecera, punto 1: en tu mano, igual.
    SIGNOS_DEFECTO = {}

    # Sobrecarrera por articulación (config.ORCA_HW_SOBRECARRERA_JOINT la sustituye entera)
    SOBRECARRERA_JOINT_DEFECTO = {"thumb_mcp": 0.0}

    # Rangos de las articulaciones en el MJCF de la OrcaHand v2 derecha (grados), para
    # comprobar que los joint_roms del config.yaml del SDK dicen lo mismo (cabecera, 2b).
    RANGO_MJCF_DEG = {
        "wrist": (-65, 35), "thumb_cmc": (-45, 33), "thumb_abd": (-18, 55),
        "thumb_mcp": (-25, 100), "thumb_dip": (-15, 107),
        "index_abd": (-25, 30), "middle_abd": (-27, 27), "ring_abd": (-27, 27),
        "pinky_abd": (-30, 30),
        **{f"{d}_mcp": (-25, 100) for d in ("index", "middle", "ring", "pinky")},
        **{f"{d}_pip": (-15, 107) for d in ("index", "middle", "ring", "pinky")},
    }

    # Debug de pulgar: True para imprimir valores cada DEBUG_CADA_N envíos
    # (a 50 envíos/s, 30 envíos ≈ 0.6 s)
    DEBUG_PULGAR = False
    DEBUG_CADA_N = 30

    # Cada tramo de interpolación dura un 20 % más que el periodo medio entre
    # fotogramas: si el siguiente llega un poco tarde (el bucle de la cámara no va a
    # ritmo fijo), la mano sigue moviéndose en vez de pararse a esperarlo (~20 ms más
    # de retraso a cambio). 1.0 = igual que GeneradorSuave.
    MARGEN_TRAMO = 1.2

    # Errores seguidos del SDK tras los que se da la mano por desconectada
    # (a 50 envíos/s, 100 ≈ 2 s: p. ej. cable USB sacado)
    MAX_ERRORES_SEGUIDOS = 100

    def __init__(self, puerto="/dev/ttyUSB0", baudrate=1000000, config_path=None,
                 clase_mano=None):
        self.puerto       = puerto
        self.baudrate     = baudrate
        self.conectado    = False
        self._hand        = None
        self._sdk_abierto = False
        self._config_path = config_path or _CONFIG_PATH
        self._clase_mano  = clase_mano        # None = orca_core.OrcaHand (p. ej. MockOrcaHand para ensayar)

        self._n      = len(self.MOTOR_A_JOINT)
        self._joints = [self.MOTOR_A_JOINT[i] for i in range(self._n)]

        # ── Parámetros (config.py → sección FLUIDEZ) ──
        self.hz         = max(1.0, float(_param("ORCA_HW_HZ", 50)))
        self.interpolar = bool(_param("ORCA_HW_INTERPOLAR", True))
        self._vmax = np.full(self._n, float(_param("ORCA_HW_VEL_MAX", 6.0)))
        self._amax = np.full(self._n, float(_param("ORCA_HW_ACEL_MAX", 60.0)))
        for joint, (v, a) in dict(_param("ORCA_HW_LIMITES_JOINT", {})).items():
            if joint in self._joints:
                k = self._joints.index(joint)
                self._vmax[k], self._amax[k] = float(v), float(a)
            else:
                print(f"⚠️  [ORCA HARDWARE] ORCA_HW_LIMITES_JOINT: joint desconocido '{joint}'")
        self.debug_tiempos = bool(_param("ORCA_HW_DEBUG_TIEMPOS", True))
        self.cada_s_debug  = float(_param("ORCA_HW_DEBUG_CADA_S", 5.0))

        # ── Traducción sim → mano real (config.py → ORCA_HW_*; ver cabecera) ──
        signos = dict(_param("ORCA_HW_SIGNOS", self.SIGNOS_DEFECTO))
        for joint in signos:
            if joint not in self._joints:
                print(f"⚠️  [ORCA HARDWARE] ORCA_HW_SIGNOS: joint desconocido '{joint}'")
        self._signo = np.array([-1.0 if float(signos.get(j, 1)) < 0 else 1.0
                                for j in self._joints])
        self.cierre_completo   = bool(_param("ORCA_HW_CIERRE_COMPLETO", True))
        self.apertura_completa = bool(_param("ORCA_HW_APERTURA_COMPLETA", False))
        self.apertura_extra    = max(0.0, float(_param("ORCA_HW_APERTURA_EXTRA_DEG", 5.0)))
        fiel = tuple(_param("ORCA_HW_TRAMO_FIEL", (0.25, 0.60)))
        self.fiel = (min(max(float(fiel[0]), 0.05), 0.9), min(max(float(fiel[1]), 0.1), 0.95))
        self.sobrecarrera      = max(0.0, float(_param("ORCA_HW_SOBRECARRERA_DEG", 4.0)))
        self.sobrecarrera_ext  = max(0.0, float(_param("ORCA_HW_SOBRECARRERA_EXT_DEG", 0.0)))
        # Sobrecarrera por articulación (grados, como máximo la general). Por defecto el pulgar
        # (thumb_mcp, motor 15) va sin sobrecarrera: empujaba contra su tope hasta la sobrecarga.
        self.sobrecarrera_joint = dict(_param("ORCA_HW_SOBRECARRERA_JOINT",
                                              self.SOBRECARRERA_JOINT_DEFECTO))
        # Arranque suave: los primeros segundos tras conectar, la mano va despacio
        # hacia el primer objetivo (p. ej. la postura del guante) en vez de a ORCA_HW_VEL_MAX.
        self.arranque_s   = max(0.0, float(_param("ORCA_HW_ARRANQUE_S", 2.0)))
        self.vel_lenta    = max(0.1, float(_param("ORCA_HW_VEL_LENTA", 1.5)))     # rad/s
        self.acel_lenta   = max(1.0, float(_param("ORCA_HW_ACEL_LENTA", 10.0)))   # rad/s²
        self._lento_hasta = 0.0          # perf_counter hasta el que se usan los límites lentos
        # Al desconectar: a la postura neutra por el propio hilo, despacio (antes: 0,12 s)
        self.neutra_al_salir = bool(_param("ORCA_HW_NEUTRA_AL_DESCONECTAR", True))
        self.aparcar_max_s   = max(0.5, float(_param("ORCA_HW_APARCAR_MAX_S", 4.0)))
        self._aparcando      = False
        # orca_core ≥ 0.14 ya no reinicia solo un motor en sobrecarga: hay que llamar a
        # poll_faults(). Cada cuánto (s); 0 = nunca. Con el orca_core viejo no hace nada.
        self.fallos_cada_s = max(0.0, float(_param("ORCA_HW_FALLOS_CADA_S", 1.0)))
        # Si falta calibrar alguna articulación, ¿dejar que init_joints() calibre la mano entera
        # al conectar? Por defecto NO: se calibra a propósito, no cada vez que arranca el programa.
        self.autocalibrar = bool(_param("ORCA_HW_AUTOCALIBRAR", False))
        self.seguimiento     = bool(_param("ORCA_HW_SEGUIMIENTO", True))
        self.cada_s_seg      = float(_param("ORCA_HW_SEGUIMIENTO_CADA_S", 3.0))
        self.umbral_seg      = float(_param("ORCA_HW_SEGUIMIENTO_UMBRAL_DEG", 6.0))
        self._rom           = {}     # joint → (lo, hi) del config.yaml del SDK (grados)
        self._rango_sdk     = {}     # joint → (lo, hi) que se puede mandar (con sobrecarrera)
        self._tramos        = {}     # joint → (xs_sim, ys_sdk) en grados, crecientes
        self._motor_directo = False  # True = sobrecarrera activa (sin el recorte del SDK)
        self._ult_pose      = None   # última pose mandada (grados, convención orca_core)

        # Candado del SDK / puerto serie. Solo el hilo de envío habla con los servos;
        # si algún día lees algo del SDK desde otro hilo (p. ej. los sensores
        # táctiles), hazlo dentro de `with mano_real.lock_sdk:`.
        self.lock_sdk  = threading.RLock()
        self._lock_obj = threading.Lock()      # protege el objetivo publicado
        self._hilo     = None
        self._activo   = False
        self._reiniciar_generador()

    # ─────────────────────────────────────────────────────────────────────────

    def _reiniciar_generador(self):
        self._q       = None                   # comando que se está enviando (rad)
        self._v       = np.zeros(self._n)      # su velocidad (rad/s)
        self._obj_ini = None                   # tramo de interpolación actual:
        self._obj_fin = None                   #   de _obj_ini a _obj_fin en _dur s
        self._t_obj   = 0.0
        self._dt_med  = 0.1                    # periodo medio entre objetivos (s)
        self._dur     = 0.1
        self._q_leida = None                   # postura real leída al conectar (rad)
        self._n_env   = 0

    # ─────────────────────────────────────────────────────────────────────────

    def conectar(self):
        print(f"🔌 [ORCA HARDWARE] Conectando en {self.puerto} @ {self.baudrate} bps...")
        try:
            self._hand = crear_orcahand(self._clase_mano, self._config_path)
            # El puerto lo manda config.PUERTO_HARDWARE, no el "port:" del config.yaml de orca_core
            # (antes self.puerto solo se imprimía). Si falla, orca_core sigue con su autodetección.
            cfg_mano = getattr(self._hand, "config", None)
            if self.puerto and str(self.puerto).lower() != "auto" and cfg_mano is not None \
                    and getattr(cfg_mano, "port", self.puerto) != self.puerto:
                try:
                    import dataclasses
                    self._hand.config = dataclasses.replace(cfg_mano, port=self.puerto)
                except Exception as e_p:
                    print(f"⚠️  [ORCA HARDWARE] No pude fijar el puerto {self.puerto} ({e_p}): "
                          f"uso el del config.yaml ({getattr(cfg_mano, 'port', '?')}).")
            # orca_core ≥ 0.14: sin el menú interactivo de puertos (bloquearía el programa)
            try:
                interactivo = "interactive" in inspect.signature(self._hand.connect).parameters
            except (TypeError, ValueError):
                interactivo = False
            ok, msg = self._hand.connect(interactive=False) if interactivo else self._hand.connect()
            if not ok:
                print(f"❌ [ORCA HARDWARE] Fallo al conectar: {msg}")
                return False
            self._sdk_abierto = True
            print("⚙️  [ORCA HARDWARE] Inicializando articulaciones (sin ir a la neutra)...")
            # move_to_neutral=False: la mano se queda donde está. Antes init_joints() la
            # llevaba a la neutra en 0,5 s y, en el orca_core viejo, pasando a modo POSITION
            # (sin límite de corriente) y vuelta: tres cortes de par (tirón) y, al cambiar de
            # modo, el motor pone Goal Current = Current Limit, así que se perdía max_current.
            # El primer movimiento ya sale de la postura real, despacio (arranque suave).
            if self.autocalibrar or bool(getattr(self._hand, "calibrated", True)):
                self._hand.init_joints(move_to_neutral=False)
            else:
                # init_joints() CALIBRARÍA LA MANO ENTERA si falta una sola articulación (en
                # orca_core 0.14, cada vez que se conecta). Se prepara igual, sin calibrar.
                print("⚠️  [ORCA HARDWARE] La mano no está calibrada del todo: NO se calibra sola "
                      "(ORCA_HW_AUTOCALIBRAR = False). Las articulaciones sin calibrar no se moverán; "
                      "calíbralas a mano con h.calibrate(joints=[...]).")
                self._hand.enable_torque()
                self._hand.set_control_mode(self._hand.config.control_mode)
                self._hand._compute_wrap_offsets_dict()
            self._aplicar_max_current()
            self._preparar_traduccion()

            self._reiniciar_generador()
            self._q_leida = self._leer_postura()
            self._aparcando = False
            self._lento_hasta = 0.0
            self.conectado = True
            self._activo   = True
            self._hilo = threading.Thread(target=self._bucle_envio,
                                          name="OrcaHW-envio", daemon=True)
            self._hilo.start()
            print(f"✅ [ORCA HARDWARE] Mano física lista — envío continuo a {self.hz:.0f} Hz "
                  f"(vel. máx {self._vmax.max():.1f} rad/s, acel. máx {self._amax.max():.0f} rad/s²).")
            return True
        except ImportError as e:
            print(f"❌ [ORCA HARDWARE] orca_core no instalado: {e}")
            return False
        except Exception as e:
            print(f"❌ [ORCA HARDWARE] Error: {e}")
            traceback.print_exc()
            return False

    def _aplicar_max_current(self):
        """Vuelve a escribir max_current del config.yaml (Goal Current) en todos los motores.
        init_joints() ya lo hace, pero si calibra, o en el orca_core viejo tras cualquier cambio
        de modo, se perdía (los Dynamixel lo resetean a Current Limit al cambiar de modo)."""
        try:
            i_max = float(self._hand.config.max_current)
        except (TypeError, ValueError, AttributeError):
            return                     # "default" (orca_core ≥ 0.14): ya lo pone orca_core
        try:
            with self.lock_sdk:
                self._hand.set_max_current(i_max)
            print(f"🔋 [ORCA HARDWARE] Goal Current = {i_max:.0f} (max_current del config.yaml)")
        except Exception as e:
            print(f"⚠️  [ORCA HARDWARE] No pude fijar max_current: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # TRADUCCIÓN SIM (MJCF, rad) ↔ ORCA_CORE (grados)
    # ─────────────────────────────────────────────────────────────────────────

    def _extremo_sim_grados(self, joint, cual):
        """Valor del sim (grados, ya con signo) que significa 'cerrado' (cual='max') o
        'abierto' (cual='min') del todo: el extremo del guante (MANUS_RANGO_ROBOT) o, con la
        cámara, el de LIMITES_CTRL (cerrado) / 0 (abierto)."""
        a_mano = dict(_param("ORCA_HW_CIERRE_SIM" if cual == "max" else "ORCA_HW_APERTURA_SIM", {}))
        if joint in a_mano:
            rad = float(a_mano[joint])
        else:
            k = self.JOINT_A_CTRL[joint]
            rango = dict(_param("MANUS_RANGO_ROBOT", {})).get(k)
            if str(_param("FUENTE_DEDOS", "camara")) == "manus" and rango is not None:
                rad = (max if cual == "max" else min)(float(rango[0]), float(rango[1]))
            elif cual == "max":
                lim = _param("LIMITES_CTRL", None)
                if lim is None:
                    return None
                rad = float(lim[k][1])
            else:
                rad = 0.0
        return float(self._signo[self._joints.index(joint)]) * math.degrees(rad)

    def _preparar_traduccion(self):
        """ROMs del config.yaml del SDK → rangos y tramos sim → real. Tras init_joints()."""
        cfg = self._hand.config
        self._rom = {j: (float(cfg.joint_roms_dict[j][0]), float(cfg.joint_roms_dict[j][1]))
                     for j in self._joints}
        # Sobrecarrera = mandar más allá del ROM, que set_joint_positions() recorta: se
        # usa el mismo cálculo del SDK (_joint_to_motor_pos) sin ese recorte.
        self._motor_directo = ((self.sobrecarrera > 0.0 or self.sobrecarrera_ext > 0.0)
                               and callable(getattr(self._hand, "_joint_to_motor_pos", None))
                               and callable(getattr(self._hand, "_set_motor_pos", None)))
        ext_f = self.sobrecarrera if self._motor_directo else 0.0
        ext_e = self.sobrecarrera_ext if self._motor_directo else 0.0
        self._rango_sdk, self._tramos = {}, {}
        for j in self.sobrecarrera_joint:
            if j not in self._joints:
                print(f"⚠️  [ORCA HARDWARE] ORCA_HW_SOBRECARRERA_JOINT: joint desconocido '{j}'")
        ext_f_general = ext_f
        for j in self._joints:
            lo, hi = self._rom[j]
            if j not in self.FLEXION:
                self._rango_sdk[j] = (lo, hi)
                continue
            ext_f = ext_f_general
            if j in self.sobrecarrera_joint:
                ext_f = min(ext_f_general, max(0.0, float(self.sobrecarrera_joint[j])))
            self._rango_sdk[j] = (lo - ext_e, hi + ext_f)
            x_a = self._extremo_sim_grados(j, "min")
            x_c = self._extremo_sim_grados(j, "max")
            if x_a is None or x_c is None or x_c - x_a < 10.0:
                continue
            k1 = x_a + self.fiel[0] * (x_c - x_a)          # zona central: mismo ángulo
            k2 = x_a + max(self.fiel[1], self.fiel[0] + 0.05) * (x_c - x_a)
            xs, ys = [k1, k2], [k1, k2]
            if self.apertura_completa:
                y_a = lo - ext_e                             # abierto del sim → tope de extensión
            elif j.startswith("thumb"):
                y_a = x_a          # pulgar: igual que el sim (las pinzas lo usan casi recto)
            else:
                y_a = max(x_a - self.apertura_extra, lo - ext_e)   # recto del sim → algo más
            if y_a < x_a - 0.5 and y_a < k1 - 1.0:
                xs.insert(0, x_a); ys.insert(0, y_a)
            if self.cierre_completo and hi + ext_f > k2 + 1.0:
                xs.append(x_c); ys.append(hi + ext_f)        # cerrado del sim → tope de flexión
            if len(xs) > 2:
                self._tramos[j] = (np.array(xs), np.array(ys))

        invertidas = [j for k, j in enumerate(self._joints) if self._signo[k] < 0]
        print("🔁 [ORCA HARDWARE] Traducción sim → mano real:")
        print("   · sentido invertido: " + (", ".join(invertidas) if invertidas else
                                            "ninguna (la mano va en el mismo sentido que el sim)"))
        if self._tramos:
            print("   · recorrido completo (sim → real, grados):")
            for j, (xs, ys) in self._tramos.items():
                ab = (f"abierto {xs[0]:6.1f} → {ys[0]:6.1f}" if abs(xs[0] - ys[0]) > 0.05
                      else "abierto  igual que el sim ")
                ce = (f"cerrado {xs[-1]:6.1f} → {ys[-1]:6.1f}" if abs(xs[-1] - ys[-1]) > 0.05
                      else "cerrado igual que el sim")
                print(f"       {j:10s} {ab}   ·   {ce}")
        excepciones = ", ".join(f"{j} {self._rango_sdk[j][1] - self._rom[j][1]:.0f}°"
                                for j in self.sobrecarrera_joint if j in self.FLEXION
                                and j in self._rango_sdk)
        print(f"   · sobrecarrera: {ext_f_general:.0f}° al cerrar"
              + (f" (salvo {excepciones})" if excepciones and ext_f_general > 0 else "")
              + f", {ext_e:.0f}° al abrir"
              + ("" if self._motor_directo or (self.sobrecarrera == 0 and self.sobrecarrera_ext == 0)
                 else "  (desactivada: este SDK no expone _joint_to_motor_pos/_set_motor_pos)"))
        print(f"   · modo {getattr(cfg, 'control_mode', '?')}, max_current = "
              f"{getattr(cfg, 'max_current', '?')} (config.yaml del SDK)")
        for linea in self.comprobar_roms():
            print("   ⚠️  " + linea)

    def comprobar_roms(self):
        """Avisos si un joint_rom del config.yaml del SDK no coincide con el rango del MJCF
        (en el sentido de la mano, ORCA_HW_SIGNOS). Ver cabecera, 2b."""
        avisos = []
        for k, j in enumerate(self._joints):
            ref = self.RANGO_MJCF_DEG.get(j)
            if ref is None or j not in self._rom:
                continue
            if self._signo[k] < 0:
                ref = (-ref[1], -ref[0])
            lo, hi = self._rom[j]
            if abs(lo - ref[0]) <= 1.0 and abs(hi - ref[1]) <= 1.0:
                continue
            if abs((hi - lo) - (ref[1] - ref[0])) <= 1.0:
                ruta = os.path.relpath(self._config_path, _RAIZ)
                avisos.append(
                    f"ROM de {j} en el SDK: [{lo:g}, {hi:g}] · en el modelo: [{ref[0]:g}, {ref[1]:g}]"
                    f" (mismo recorrido, desplazado {ref[0] - lo:+g}°). Si los topes reales son los "
                    f"del modelo, la mano real va {ref[0] - lo:+g}° por delante del sim"
                    f"{' (+ = hacia el pulgar)' if j.endswith('_abd') and j != 'thumb_abd' else ''}. "
                    f"Para igualarlos: en {ruta} pon  {j}: [{ref[0]:g}, {ref[1]:g}]  "
                    f"(mismo recorrido: NO hace falta recalibrar).")
            else:
                avisos.append(
                    f"ROM de {j} en el SDK: [{lo:g}, {hi:g}] · en el modelo: [{ref[0]:g}, {ref[1]:g}]"
                    f" (recorrido distinto: la mano real y el sim no coincidirán en esa articulación).")
        return avisos

    def _a_sdk(self, q):
        """q (orden de motor, rad, convención sim) → {joint: grados orca_core}, recortado."""
        pose = {}
        for k, j in enumerate(self._joints):
            g = self._signo[k] * math.degrees(float(q[k]))
            t = self._tramos.get(j)
            if t is not None:
                g = _tramo(g, t[0], t[1])
            lo, hi = self._rango_sdk.get(j, (-1e9, 1e9))
            pose[j] = min(max(g, lo), hi)
        return pose

    def _desde_sdk(self, grados, parcial=False):
        """{joint: grados orca_core} → q (orden de motor, rad, convención sim) o None.
        Con parcial=True, las articulaciones que faltan (sin calibrar) quedan en NaN."""
        q = np.empty(self._n)
        for k, j in enumerate(self._joints):
            g = grados.get(j)
            if g is None:
                if parcial:
                    q[k] = np.nan
                    continue
                return None
            t = self._tramos.get(j)
            if t is not None:
                g = _tramo(float(g), t[1], t[0])
            q[k] = math.radians(self._signo[k] * float(g))
        return q

    # ─────────────────────────────────────────────────────────────────────────

    def _leer_postura(self):
        """
        Postura REAL de la mano (rad, orden de motor, convención del sim), para que el
        primer movimiento salga de donde está la mano y no dé un salto. Si no se puede
        leer, devuelve None y se parte del primer objetivo (como antes).
        (Antes no funcionaba: get_joint_position() devuelve un OrcaJointPositions, no un
        dict ni una lista, y siempre se caía al "no se pudo leer".)
        Una articulación SIN CALIBRAR (p. ej. thumb_mcp) queda en NaN y solo ella parte del
        primer objetivo; antes, por una sola, TODA la mano saltaba al primer objetivo (tirón).
        """
        try:
            with self.lock_sdk:
                r = self._hand.get_joint_position()
            grados = r.as_dict() if hasattr(r, "as_dict") else dict(r)
            q = self._desde_sdk(grados, parcial=True)
            if q is None or not np.any(np.isfinite(q)):
                raise ValueError("no hay ninguna articulación calibrada")
            faltan = [j for k, j in enumerate(self._joints) if not np.isfinite(q[k])]
            print(f"📍 [ORCA HARDWARE] Postura inicial leída (muñeca {grados['wrist']:.0f}°, "
                  f"índice MCP {grados['index_mcp']:.0f}°): el primer movimiento saldrá de "
                  f"ahí, sin salto.")
            if faltan:
                print(f"⚠️  [ORCA HARDWARE] Sin calibrar (no se pueden leer ni mover): "
                      f"{', '.join(faltan)}. Recalíbralas.")
            return q
        except Exception as e:
            print(f"ℹ️  [ORCA HARDWARE] No se pudo leer la postura inicial ({e}): el primer "
                  "objetivo se enviará directamente (como antes).")
            return None

    def salud(self):
        """Temperatura de cada servo y errores de hardware: dict(temps {id: °C}, temp_max, errores_hw [id]); None si no
        se puede leer. Con el candado del SDK (~ms)."""
        if self._hand is None:
            return None
        cliente = self._hand._motor_client
        ids = list(self._hand.config.motor_ids)
        with self.lock_sdk:
            t = cliente.read_temperature() if hasattr(cliente, "read_temperature") else None
            err = cliente.read_hardware_errors(ids) if hasattr(cliente, "read_hardware_errors") else {}
        temps = {} if t is None else {int(i): float(v) for i, v in zip(ids, list(t))}
        return dict(temps=temps, temp_max=max(temps.values()) if temps else None,
                    errores_hw=sorted(int(i) for i, v in (err or {}).items() if v))

    def estado_real(self):
        """
        Lee la mano: {joint: (pedido°, real°, fracción de max_current)}, en grados de
        orca_core. 'pedido' es lo último que se mandó (None si aún nada). ~2-4 ms.
        """
        if self._hand is None:
            return {}
        cliente = self._hand._motor_client
        with self.lock_sdk:
            if hasattr(cliente, "read_position_velocity_current"):     # orca_core ≥ 0.14
                r = cliente.read_position_velocity_current()
                pos, cur = r.position, r.current
            else:                                                      # orca_core viejo
                pos, _vel, cur = cliente.read_pos_vel_cur()
            reales = self._hand._motor_to_joint_pos(pos)
        cfg = self._hand.config
        lector = getattr(cliente, "_pos_vel_cur_reader", None)
        escala = float(getattr(lector, "cur_scale", 1.0) or 1.0)   # misma unidad que Goal Current
        try:
            i_max = max(float(cfg.max_current), 1.0)
        except (TypeError, ValueError):                             # max_current: default
            i_max = float(getattr(cliente, "default_max_current_ma", 300.0))
        idx = {mid: i for i, mid in enumerate(cfg.motor_ids)}
        pedida = self._ult_pose or {}
        out = {}
        for j in self._joints:
            mid = cfg.joint_to_motor_map.get(j)
            frac = abs(float(cur[idx[mid]])) / escala / i_max if mid in idx else float("nan")
            out[j] = (pedida.get(j), reales.get(j), frac)
        return out

    def _informe_seguimiento(self):
        """Avisa de lo que no llega (solo articulaciones cuyo comando ya está quieto)."""
        quietas = {j for k, j in enumerate(self._joints) if abs(self._v[k]) < 0.3}
        filas = analizar_seguimiento(self, self.estado_real(), self.umbral_seg, quietas)
        if filas:
            print("\n🔎 [ORCA HARDWARE] No llegan a lo pedido:")
            for f in filas:
                print("   " + f)

    # ─────────────────────────────────────────────────────────────────────────

    def _interpolado(self, t):
        """Punto del tramo actual (de _obj_ini a _obj_fin) en el instante t."""
        s = min(max((t - self._t_obj) / self._dur, 0.0), 1.0)
        return self._obj_ini + s * (self._obj_fin - self._obj_ini)

    def enviar_posiciones(self, array_radianes):
        """
        PUBLICA el objetivo (hardware_target[], orden de motor, radianes, convención del
        sim) y vuelve enseguida. Quien habla con los servos es el hilo de envío.
        Se puede llamar a cualquier ritmo (en teleoperación, una vez por fotograma).
        """
        if not self.conectado or self._aparcando:    # al desconectar manda la neutra, no tú
            return False
        try:
            obj = np.array([float(array_radianes[i]) for i in range(self._n)])
        except (IndexError, TypeError, ValueError) as e:
            print(f"⚠️  [ORCA HARDWARE] Objetivo no válido: {e}")
            return False
        if not np.all(np.isfinite(obj)):
            return False
        self._publicar(obj)
        return True

    def _publicar(self, obj):
        """Deja 'obj' (rad, orden de motor, sim) como objetivo del hilo de envío."""
        ahora = time.perf_counter()
        with self._lock_obj:
            if self._obj_fin is None:                        # primer objetivo
                inicio = self._q_leida if self._q_leida is not None else obj
                self._obj_ini = np.where(np.isfinite(inicio), inicio, obj)
            else:
                dt = ahora - self._t_obj
                if dt > 1e-4:                                # periodo real entre objetivos
                    dt = min(max(dt, 0.02), 0.25)
                    self._dt_med = 0.7 * self._dt_med + 0.3 * dt
                # el tramo nuevo empieza donde va AHORA la interpolación → continuidad
                self._obj_ini = self._interpolado(ahora)
            self._obj_fin = obj
            self._t_obj   = ahora
            self._dur     = self.MARGEN_TRAMO * self._dt_med if self.interpolar else 1e-6

    # ─────────────────────────────────────────────────────────────────────────

    def _paso_generador(self, ref, dt):
        """Lleva el comando hacia 'ref' con velocidad y aceleración limitadas."""
        e  = ref - self._q
        ae = np.abs(e)
        vmax, amax = self._vmax, self._amax
        if self._aparcando or time.perf_counter() < self._lento_hasta:   # arranque / aparcar
            vmax = np.minimum(vmax, self.vel_lenta)
            amax = np.minimum(amax, self.acel_lenta)
        # velocidad máxima con la que aún se puede FRENAR a tiempo (perfil trapezoidal)
        v_des = np.sign(e) * np.minimum(np.minimum(vmax, np.sqrt(2.0 * amax * ae)),
                                        ae / dt)
        self._v += np.clip(v_des - self._v, -amax * dt, amax * dt)
        self._q += self._v * dt

    def _enviar_sdk(self):
        """Manda el comando actual al SDK (grados, convención orca_core). Devuelve lo que tardó (s)."""
        pose = self._a_sdk(self._q)
        t0 = time.perf_counter()
        with self.lock_sdk:
            if self._motor_directo:
                # Lo mismo que hace set_joint_positions() del SDK (signos de motor, wraps,
                # calibración) pero SIN su recorte al ROM, para dejar pasar la sobrecarrera
                # de las flexiones (ya recortada en _a_sdk a ROM + ORCA_HW_SOBRECARRERA_DEG).
                self._hand._set_motor_pos(self._hand._joint_to_motor_pos(pose))
            else:
                self._hand.set_joint_positions(pose)  # el SDK recorta a los ROMs
        dur = time.perf_counter() - t0
        self._ult_pose = pose

        self._n_env += 1
        if self.DEBUG_PULGAR and self._n_env % self.DEBUG_CADA_N == 0:
            print(
                f"[PULGAR] cmc={pose['thumb_cmc']:6.1f}°  abd={pose['thumb_abd']:6.1f}°  "
                f"mcp={pose['thumb_mcp']:6.1f}°  dip={pose['thumb_dip']:6.1f}°"
            )
        return dur

    def _bucle_envio(self):
        """Hilo de envío: comando continuo a ORCA_HW_HZ."""
        periodo = 1.0 / self.hz
        t_sig   = time.perf_counter()
        t_prev  = None
        # estadística de tiempos
        t_rep, n_rep, sdk_sum, sdk_max = time.perf_counter(), 0, 0.0, 0.0
        aviso_lento = False
        errores, t_ult_error = 0, 0.0
        t_seg = time.perf_counter()
        t_fallos = time.perf_counter()
        vigilar_fallos = self.fallos_cada_s > 0 and callable(getattr(self._hand, "poll_faults", None))

        while self._activo:
            ahora = time.perf_counter()
            with self._lock_obj:
                ref = None if self._obj_fin is None else self._interpolado(ahora)

            if ref is not None:                       # hasta el primer objetivo, no se envía nada
                if self._q is None:                   # arranque: desde la postura real
                    ini = self._q_leida if self._q_leida is not None else ref
                    self._q = np.where(np.isfinite(ini), ini, ref)
                    self._v[:] = 0.0
                    t_prev = ahora
                    self._lento_hasta = ahora + self.arranque_s     # arranque suave
                dt = min(max(ahora - t_prev, 1e-3), 0.1)
                t_prev = ahora
                self._paso_generador(ref, dt)

                try:
                    dur = self._enviar_sdk()
                    errores = 0
                    n_rep  += 1
                    sdk_sum += dur
                    sdk_max  = max(sdk_max, dur)
                except Exception as e:
                    errores += 1
                    if ahora - t_ult_error > 1.0:      # como mucho un aviso por segundo
                        print(f"⚠️  [ORCA HARDWARE] Error enviando posiciones: {e}")
                        t_ult_error = ahora
                    if errores >= self.MAX_ERRORES_SEGUIDOS:
                        print("❌ [ORCA HARDWARE] Demasiados errores seguidos: se deja de "
                              "enviar (¿cable USB o alimentación de la mano?).")
                        self.conectado = False
                        self._activo   = False
                        break

            # ── Fallos de los motores (orca_core ≥ 0.14): sobrecarga, temperatura… ──
            # orca_core los detecta, pero solo actúa (reiniciar el motor y devolverle modo,
            # Goal Current y par) cuando se le llama. Tras 5 reinicios por carga de un mismo
            # motor lo deja parado: es un problema mecánico (tendón, tope) y hay que mirarlo.
            if vigilar_fallos and ahora - t_fallos >= self.fallos_cada_s:
                t_fallos = ahora
                try:
                    with self.lock_sdk:
                        acciones = self._hand.poll_faults()
                    for a in acciones or ():
                        if a.kind in ("log", "notify"):      # esos ya los escribe orca_core
                            continue
                        joint = self._hand.config.motor_to_joint_dict.get(a.motor_id, "?")
                        print(f"🩺 [ORCA HARDWARE] Motor {a.motor_id} ({joint}): {a.kind} — "
                              f"{getattr(a, 'reason', '')}")
                except Exception as e:
                    vigilar_fallos = False
                    print(f"⚠️  [ORCA HARDWARE] Vigilancia de fallos desactivada: {e}")

            # ── Seguimiento: ¿llega la mano real a lo que se le pide? ──
            if self.seguimiento and self._ult_pose is not None and ahora - t_seg >= self.cada_s_seg:
                t_seg = ahora
                try:
                    self._informe_seguimiento()
                except Exception as e:
                    self.seguimiento = False
                    print(f"⚠️  [ORCA HARDWARE] Seguimiento desactivado (no se pudo leer la mano: {e})")

            # ── Informe periódico: envíos/s reales y lo que tarda el SDK ──
            if ahora - t_rep >= self.cada_s_debug and n_rep > 0:
                media = sdk_sum / n_rep
                if self.debug_tiempos:
                    print(f"\n📶 [ORCA HARDWARE] {n_rep / (ahora - t_rep):4.1f} envíos/s · "
                          f"SDK: media {1000 * media:.1f} ms, máx {1000 * sdk_max:.1f} ms")
                if media > 0.5 * periodo and not aviso_lento:
                    aviso_lento = True
                    print(f"⚠️  [ORCA HARDWARE] Cada envío tarda {1000 * media:.1f} ms (más de medio "
                          f"periodo de {1000 * periodo:.0f} ms). Si el adaptador es FTDI (U2D2), "
                          f"pon su latency_timer a 1 ms; si no mejora, baja ORCA_HW_HZ.")
                t_rep, n_rep, sdk_sum, sdk_max = ahora, 0, 0.0, 0.0

            # ── Ritmo fijo ──
            t_sig += periodo
            espera = t_sig - time.perf_counter()
            if espera > 0:
                time.sleep(espera)
            else:
                t_sig = time.perf_counter()           # vamos tarde: no se intenta "recuperar"

    # ─────────────────────────────────────────────────────────────────────────

    def _parar_hilo(self):
        self._activo = False
        h = self._hilo
        if h is not None and h.is_alive() and h is not threading.current_thread():
            h.join(timeout=1.0)
        self._hilo = None

    def _aparcar(self):
        """Lleva la mano a la postura neutra del config.yaml A TRAVÉS DEL HILO DE ENVÍO, con
        los límites lentos (ORCA_HW_VEL_LENTA / ACEL_LENTA), y espera a que llegue (como mucho
        ORCA_HW_APARCAR_MAX_S). Sustituye a set_neutral_position(num_steps=6, step_size=0.02):
        0,12 s hasta la neutra desde donde estuviera (tirón) y, en el orca_core viejo, en modo
        POSITION sin límite de corriente. Devuelve True si ha llegado."""
        if not (self._activo and self._hilo is not None and self._hilo.is_alive()):
            return False
        neutra = getattr(self._hand.config, "neutral_position", None) or {}
        q_neutra = self._desde_sdk({j: float(v) for j, v in neutra.items()})
        if q_neutra is None or not np.all(np.isfinite(q_neutra)):
            return False
        if self._q is None and self._q_leida is None:
            return False               # no se sabe dónde está la mano: mejor no moverla
        print("🔌 [ORCA HARDWARE] Volviendo despacio a la posición neutral...")
        self._aparcando = True
        self._publicar(q_neutra)
        t_fin = time.perf_counter() + self.aparcar_max_s
        while time.perf_counter() < t_fin and self._activo:
            q, v = self._q, self._v
            if q is not None and np.max(np.abs(q - q_neutra)) < 0.02 and np.max(np.abs(v)) < 0.05:
                time.sleep(0.15)       # que los servos terminen de llegar
                return True
            time.sleep(0.02)
        print("⚠️  [ORCA HARDWARE] La mano no ha llegado del todo a la neutra (sigo).")
        return False

    def desconectar(self):
        if self.neutra_al_salir and self.conectado:
            try:
                self._aparcar()
            except Exception as e:
                print(f"⚠️  [ORCA HARDWARE] No pude llevarla a la neutra: {e}")
        self._parar_hilo()                            # primero se calla el hilo de envío
        self.conectado = False
        self._aparcando = False
        if self._hand is None or not self._sdk_abierto:
            return
        try:
            with self.lock_sdk:
                self._hand.disconnect()               # quita el par y cierra el puerto
            print("✅ [ORCA HARDWARE] Mano desconectada.")
        except Exception as e:
            print(f"⚠️  [ORCA HARDWARE] Error al desconectar: {e}")
        finally:
            self._sdk_abierto = False