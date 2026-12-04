#!/usr/bin/env python3
"""
Junta las fuentes ya convertidas (<DATOS>/convertidos/*) en un dataset de YOLO listo para entrenar:
    <DATOS>/yolo/<nombre>/images/{train,val}, labels/{train,val} y <nombre>.yaml

    python unir_datasets.py --nombre herramientas_v1                       # todas las fuentes
    python unir_datasets.py --nombre herramientas_v1 --repetir propias_sala=5   # vuestras fotos pesan x5
    python unir_datasets.py --nombre eval_mango_humano --fuentes paco handal --solo-val   # para evaluar el mango

MANGOS COMPLETOS, imagen a imagen: en una imagen en la que alguna herramienta NO tiene su mango
marcado, ese mango sin marcar le enseñaría a YOLO que un mango es «fondo». Antes se miraba por fuente (las fuentes
sin NINGÚN mango se dejaban fuera, salvo con --incluir-sin-mango, que es lo que hacía la fase 2 de publicos.sh) y
entraban, por ejemplo, todas las amoladoras, palas o paletas del dataset de obra sin su mango. Ahora:
  · cada herramienta tiene que tener un mango (al menos la mitad del mango dentro de ella); si no, la imagen
    entera se queda fuera (train y val), y al final se dice cuántas herramientas de cada clase se han perdido;
  · las clases de «sin_mango» (clases.yaml: flexómetro, nivel…) no lo necesitan, y si el modelo de la fase 1 les
    puso un mango, se le quita (que todas las de esa clase digan lo mismo);
  · --sin-filtro-mango: como antes (para comparar).
Los archivos se enlazan (no se copian): no ocupa más disco. Las etiquetas que cambian se escriben nuevas.
"""
import argparse
import glob
import json
import os
import random
import shutil
from collections import Counter

import yaml

from comun import asignar_mangos, cargar_config, dir_datos, ids_sin_mango, instancias_de


def enlazar(origen, destino):
    if os.path.exists(destino):
        os.remove(destino)
    try:
        os.link(origen, destino)
    except OSError:
        shutil.copyfile(origen, destino)


def clases_de(dir_fuente):
    """Lista de clases con la que se convirtió la fuente (la guarda info.json); None si no consta."""
    try:
        with open(os.path.join(dir_fuente, "info.json"), encoding="utf-8") as f:
            return json.load(f).get("clases")
    except (OSError, ValueError):
        return None


def contar(dir_fuente, n_clases):
    c = Counter()
    for txt in glob.glob(os.path.join(dir_fuente, "labels", "*", "*.txt")):
        with open(txt) as f:
            for linea in f:
                if linea.strip():
                    c[int(linea.split()[0])] += 1
    return c


def filtrar_mangos(lineas, sin_mango):
    """(líneas que quedan, clases de las herramientas que no tienen mango). Si la segunda no está vacía, la imagen
    no vale. Los mangos de las herramientas de sin_mango se quitan."""
    inst = instancias_de(lineas)
    if not any(c == 0 for c, _ in inst) and not any(c != 0 and c not in sin_mango for c, _ in inst):
        return lineas, []                                # sin mangos ni herramientas que lo necesiten: tal cual
    asignado, sin = asignar_mangos(inst, sin_mango)
    quitar = {j for j, i in asignado.items() if i is not None and inst[i][0] in sin_mango}
    validas = [l for l in lineas if len(l.split()) >= 7]
    quedan = [l for k, l in enumerate(validas) if k not in quitar]
    return quedan, [inst[i][0] for i in sin]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nombre", default="herramientas_v1")
    ap.add_argument("--fuentes", nargs="*", default=None, help="por defecto, todas las de convertidos/")
    ap.add_argument("--repetir", nargs="*", default=[], metavar="FUENTE=N",
                    help="repetir N veces las imágenes de TRAIN de una fuente (las vuestras pesan más)")
    ap.add_argument("--max", nargs="*", default=[], metavar="FUENTE=N",
                    help="como mucho N imágenes de TRAIN de esa fuente (para que HANDAL no se coma a las demás)")
    ap.add_argument("--sin-filtro-mango", action="store_true",
                    help="no mirar imagen a imagen si cada herramienta tiene su mango (como antes del 30-nov)")
    ap.add_argument("--incluir-sin-mango", action="store_true",
                    help="solo con --sin-filtro-mango: no dejar fuera las fuentes sin ningún mango")
    ap.add_argument("--solo-val", action="store_true",
                    help="solo la parte de validación (para evaluar: yolo segment val …)")
    a = ap.parse_args()

    cfg = cargar_config()
    nombres = cfg["clases"]
    sin_mango = ids_sin_mango(cfg)
    filtro = not a.sin_filtro_mango
    base = os.path.join(dir_datos(), "convertidos")
    # las fuentes «eval_*» (fotos de la sala para EVALUAR, LEEME §6) no se entrenan nunca: fuera de «todas» y, pedidas
    # a mano, solo con --solo-val
    fuentes = a.fuentes or sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))
                                  and not d.startswith("eval_"))
    evals = [f for f in fuentes if f.startswith("eval_")]
    if evals and not a.solo_val:
        raise SystemExit(f"{', '.join(evals)}: son fotos para EVALUAR (eval_*) y no se pueden entrenar. Para "
                         "evaluar con ellas: --solo-val (LEEME §6).")
    repetir = {k: int(v) for k, v in (x.split("=") for x in a.repetir)}
    maximo = {k: int(v) for k, v in (x.split("=") for x in a.max)}
    destino = os.path.join(dir_datos(), "yolo", a.nombre)
    if os.path.isdir(destino):
        shutil.rmtree(destino)
    partes = ("val",) if a.solo_val else ("train", "val")
    for s in partes:
        os.makedirs(os.path.join(destino, "images", s))
        os.makedirs(os.path.join(destino, "labels", s))

    total = {"train": Counter(), "val": Counter()}
    fuera = Counter()                                    # herramientas (por clase) en imágenes que se quedan fuera
    imgs, imgs_fuera = Counter(), Counter()
    for fu in fuentes:
        d = os.path.join(base, fu)
        if fu + "_mango" in fuentes and os.path.isdir(d + "_mango"):
            print(f"· {fu}: se usa su versión con mango ({fu}_mango)")
            continue
        if not os.path.isdir(d):
            print(f"⚠ {fu}: no está en {base}, se salta")
            continue
        otras = clases_de(d)
        if otras != nombres:
            print(f"⚠ {fu}: se convirtió con " + ("otra lista de clases" if otras else "una versión anterior") +
                  " de clases.yaml → fuera. Vuelve a convertirlo (publicos.sh convertir, o su convertir_*.py)")
            continue
        if not filtro:
            c = contar(d, len(nombres))
            herramientas = sum(v for k, v in c.items() if k != 0)
            if herramientas and not c[0] and not a.incluir_sin_mango:
                print(f"⚠ {fu}: tiene herramientas pero NINGÚN mango → fuera (ver --incluir-sin-mango)")
                continue
        n_rep = repetir.get(fu, 1)
        n_fuera_fu = 0
        for s in partes:
            lista = sorted(glob.glob(os.path.join(d, "images", s, "*")))
            if s == "train" and fu in maximo and len(lista) > maximo[fu]:
                lista = [lista[i] for i in sorted(random.Random(0).sample(range(len(lista)), maximo[fu]))]
            for img in lista:
                stem = os.path.splitext(os.path.basename(img))[0]
                lab = os.path.join(d, "labels", s, stem + ".txt")
                if not os.path.exists(lab):
                    continue
                with open(lab) as f:
                    lineas = [l.strip() for l in f if l.strip()]
                cambia = False
                if filtro:
                    quedan, sin = filtrar_mangos(lineas, sin_mango)
                    if sin:
                        fuera.update(c for c, _ in instancias_de(lineas) if c != 0)
                        n_fuera_fu += 1
                        imgs_fuera[s] += 1
                        continue
                    cambia = len(quedan) != len(lineas)
                    lineas = quedan
                clases = [int(l.split()[0]) for l in lineas]
                for r in range(n_rep if s == "train" else 1):
                    suf = f"_r{r}" if r else ""
                    enlazar(img, os.path.join(destino, "images", s, stem + suf + os.path.splitext(img)[1]))
                    lab_dest = os.path.join(destino, "labels", s, stem + suf + ".txt")
                    if cambia:
                        with open(lab_dest, "w") as f:
                            f.write("\n".join(lineas) + ("\n" if lineas else ""))
                    else:
                        enlazar(lab, lab_dest)
                    total[s].update(clases)
                    imgs[s] += 1
        print(f"✓ {fu}" + (f" (x{n_rep} en train)" if n_rep > 1 else "") + (f" (máx. {maximo[fu]} en train)" if fu in maximo else "")
              + (f" · {n_fuera_fu} imágenes fuera: alguna herramienta sin su mango" if n_fuera_fu else ""))

    ruta_yaml = os.path.join(destino, a.nombre + ".yaml")
    with open(ruta_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(dict(path=destino, train="images/val" if a.solo_val else "images/train", val="images/val",
                            names={i: n for i, n in enumerate(nombres)}), f, allow_unicode=True, sort_keys=False)
    with open(os.path.join(destino, "resumen.json"), "w", encoding="utf-8") as f:
        json.dump(dict(fuentes=fuentes, imagenes=imgs, imagenes_fuera_sin_mango=imgs_fuera, filtro_mango=filtro,
                       sin_mango=[nombres[i] for i in sorted(sin_mango)],
                       instancias={s: {nombres[k]: v for k, v in sorted(total[s].items())} for s in total},
                       fuera_sin_mango={nombres[k]: v for k, v in sorted(fuera.items())}),
                  f, indent=2, ensure_ascii=False)

    print(f"\n{'clase':16s} {'train':>8s} {'val':>8s}" + (f" {'fuera*':>8s}" if filtro else ""))
    perdidas = []
    for i, n in enumerate(nombres):
        dentro = total["train"][i] + total["val"][i]
        print(f"{n:16s} {total['train'][i]:8d} {total['val'][i]:8d}" + (f" {fuera[i]:8d}" if filtro else "")
              + ("   ← sin ejemplos" if not total['train'][i] and not a.solo_val else "")
              + ("   (sin mango)" if i in sin_mango else ""))
        if filtro and i != 0 and fuera[i] and fuera[i] >= dentro:
            perdidas.append((n, fuera[i], dentro))
    print(f"{'IMÁGENES':16s} {imgs['train']:8d} {imgs['val']:8d}" + (f" {sum(imgs_fuera.values()):8d}" if filtro else ""))
    if filtro:
        print("\n* fuera: herramientas en imágenes que no entran porque alguna herramienta no tiene su mango.")
        for n, f_, d_ in perdidas:
            print(f"⚠ {n}: se queda fuera la mitad o más ({f_} fuera, {d_} dentro). O se le marca el mango a unas "
                  f"cuantas (CVAT con SAM, 1 clic) o, si se coge por el cuerpo, se añade a «sin_mango» en clases.yaml.")
    print(f"\n✅ Dataset listo: {ruta_yaml}")


if __name__ == "__main__":
    main()
