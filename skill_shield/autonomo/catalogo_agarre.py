"""
Catálogo de agarre por clase de herramienta (herramientas_agarre.yaml, junto a este archivo).

Cómo se coge cada clase del YOLO: postura de preagarre y de cierre, cuánto aprieta, dedos que no cierran (el índice
en el gatillo del taladro), dónde se coge a lo largo del mango y el diámetro del mango si no se quiere el que mide la
cámara. No hay pesos: lo que pesa cada herramienta lo mide el FR5 al cogerla (Tarea, pesos aprendidos en
calibraciones/datos/pesos_herramientas.json). Lo que no diga una clase sale de «defecto».
"""
import json
import os

RUTA_DEFECTO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "herramientas_agarre.yaml")


def cargar(ruta=None):
    """{clase: dict} del catálogo ({} si no está). Las posturas, con las claves en entero (ctrl de la mano)."""
    ruta = ruta or RUTA_DEFECTO
    if not os.path.exists(ruta):
        return {}
    import yaml
    with open(ruta, encoding="utf-8") as f:
        d = yaml.safe_load(f) or {}
    out = {}
    for clase, v in d.items():
        v = dict(v or {})
        for k in ("preagarre", "agarre"):
            if v.get(k) is not None:
                v[k] = {int(i): float(a) for i, a in v[k].items()}
        out[str(clase).lower()] = v
    return out


def datos_clase(cat, clase):
    """Lo del catálogo para una clase: «defecto» con lo de esa clase encima."""
    d = dict((cat or {}).get("defecto") or {})
    d.update((cat or {}).get(str(clase or "").lower()) or {})
    return d


def postura_con_libres(agarre, preagarre, dedos_libres):
    """La postura de cierre con los dedos libres (nombres de DEDOS_CTRL) quietos en la de preagarre."""
    from skill_shield.autonomo.ejecucion import DEDOS_CTRL
    out = dict(agarre)
    for dedo in dedos_libres or ():
        for k in DEDOS_CTRL.get(dedo, ()):
            out[k] = float(preagarre.get(k, 0.0))
    return out


def punto_en_el_mango(p, eje_mango, largo, zona):
    """Dónde coger a lo largo del mango: p es su centro (lo que se ve), eje_mango va del mango hacia la cabeza.
    zona 0 = junto a la cabeza, 1 = el extremo del mango; None = el centro."""
    import numpy as np
    if zona is None or not largo:
        return np.asarray(p, float)
    return np.asarray(p, float) + (0.5 - float(zona)) * float(largo) * np.asarray(eje_mango, float)


# ── pesos que ha medido el FR5 (no se inventa ninguno) ──
def leer_pesos(ruta):
    try:
        with open(ruta, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def guardar_peso(ruta, clase, kg, n_max=5):
    """Añade lo que ha medido el FR5 para esta clase (se guardan las últimas n_max) y devuelve la mediana."""
    import numpy as np
    d = leer_pesos(ruta)
    v = (list(d.get(str(clase), {}).get("medidas", [])) + [round(float(kg), 3)])[-n_max:]
    d[str(clase)] = dict(medidas=v, kg=round(float(np.median(v)), 3))
    try:
        os.makedirs(os.path.dirname(ruta), exist_ok=True)
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2, ensure_ascii=False)
    except OSError:
        pass
    return d[str(clase)]["kg"]


def peso_aprendido(ruta, clase, n_min=2):
    """kg medidos por el FR5 para esta clase (mediana) si hay al menos n_min medidas; si no, None."""
    e = leer_pesos(ruta).get(str(clase)) or {}
    return e.get("kg") if len(e.get("medidas") or []) >= n_min else None
