#!/usr/bin/env python3
"""
Usa un modelo ya entrenado para ahorrar trabajo de etiquetado. Dos usos:

1) Preetiquetar vuestras fotos para corregirlas en CVAT (mucho más rápido que dibujar desde cero):
    python preetiquetar.py --modelo runs/segment/herramientas_v1/weights/best.pt \
                           --imagenes <DATOS>/propias/sala_martillos/images
   → <DATOS>/propias/sala_martillos/cvat_preetiquetas.zip (formato «Ultralytics YOLO Segmentation»):
     en CVAT, la tarea con esas fotos → Actions → Upload annotations → ese formato → el zip.

2) Poner el MANGO a una fuente que solo trae la herramienta (Roboflow, cajas pasadas por SAM…):
    python preetiquetar.py --modelo …/best.pt --completar-mango rf_tools_segmentation_0jsgu
   → nueva fuente <fuente>_mango en convertidos/: sus etiquetas + los mangos que el modelo ve DENTRO de
     una herramienta ya etiquetada (con confianza ≥ --conf). Revisadla con revisar.py antes de usarla.
"""
import argparse
import glob
import json
import os
import shutil
import zipfile
from collections import Counter

import numpy as np
import yaml

from comun import asignar_mangos, cargar_config, dir_datos, ids_sin_mango, instancias_de, poligono_a_mascara


def predecir(modelo, ruta, conf, imgsz):
    r = modelo.predict(ruta, conf=conf, imgsz=imgsz, retina_masks=True, verbose=False)[0]
    if r.masks is None:
        return []
    return [(int(c), float(s), np.asarray(p, np.float64).reshape(-1).tolist())
            for c, s, p in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.masks.xyn) if len(p) >= 3]


def para_cvat(modelo, carpeta_img, conf, imgsz, nombres):
    base = os.path.dirname(os.path.abspath(carpeta_img.rstrip("/")))
    tmp = os.path.join(base, "cvat_preetiquetas")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "labels", "train"))
    imgs = sorted(f for f in glob.glob(os.path.join(carpeta_img, "*")) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    with open(os.path.join(tmp, "train.txt"), "w") as lista:
        for i, ruta in enumerate(imgs):
            nombre = os.path.basename(ruta)
            with open(os.path.join(tmp, "labels", "train", os.path.splitext(nombre)[0] + ".txt"), "w") as f:
                for c, _, p in predecir(modelo, ruta, conf, imgsz):
                    f.write(f"{c} " + " ".join(f"{v:.6f}" for v in p) + "\n")
            lista.write(f"data/images/train/{nombre}\n")
            if i % 50 == 0:
                print(f"   {i}/{len(imgs)}", flush=True)
    with open(os.path.join(tmp, "data.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(dict(path=".", train="train.txt", names=dict(enumerate(nombres))), f, allow_unicode=True)
    zip_ruta = tmp + ".zip"
    with zipfile.ZipFile(zip_ruta, "w", zipfile.ZIP_DEFLATED) as z:
        for d, _, fs in os.walk(tmp):
            for fn in fs:
                z.write(os.path.join(d, fn), os.path.relpath(os.path.join(d, fn), tmp))
    print(f"✅ {len(imgs)} imágenes preetiquetadas → {zip_ruta}")


def completar_mango(modelo, fuente, conf, imgsz, dentro_min, res=512):
    """A cada herramienta etiquetada que NO tiene mango se le pone el que el modelo ve dentro de ella.
    (30-nov, tarde) Herramienta a herramienta: antes solo se completaban las imágenes sin NINGÚN mango y valía
    cualquier mango que cayera en cualquier herramienta. Ahora a cada herramienta sin mango (las de «sin_mango» de
    clases.yaml no lo llevan) se le pone UNO, el de más confianza que caiga dentro de ella, y al final se dice, por
    clase, cuántas siguen sin mango: esas imágenes las dejará fuera unir_datasets.py."""
    cfg = cargar_config()
    nombres, sin_mango = cfg["clases"], ids_sin_mango(cfg)
    orig = os.path.join(dir_datos(), "convertidos", fuente)
    dest = orig + "_mango"
    shutil.rmtree(dest, ignore_errors=True)
    n_img = n_mangos = 0
    puestos, siguen = Counter(), Counter()
    for split in ("train", "val"):
        os.makedirs(os.path.join(dest, "images", split))
        os.makedirs(os.path.join(dest, "labels", split))
        for img in sorted(glob.glob(os.path.join(orig, "images", split, "*"))):
            stem = os.path.splitext(os.path.basename(img))[0]
            with open(os.path.join(orig, "labels", split, stem + ".txt")) as f:
                lineas = [l.strip() for l in f if l.strip()]
            inst = instancias_de(lineas)
            _, faltan = asignar_mangos(inst, sin_mango, res=res)
            nuevas = []
            if faltan:
                huecos = {i: poligono_a_mascara(inst[i][1], res, res).astype(bool) for i in faltan}
                preds = sorted(((s, p) for c, s, p in predecir(modelo, img, conf, imgsz) if c == 0), reverse=True)
                for s, p in preds:                       # de más a menos confianza
                    if not huecos:
                        break
                    m = poligono_a_mascara(p, res, res).astype(bool)
                    area = int(m.sum())
                    if not area:
                        continue
                    i = max(huecos, key=lambda k: int(np.logical_and(m, huecos[k]).sum()))
                    if float(np.logical_and(m, huecos[i]).sum()) / area >= dentro_min:
                        nuevas.append("0 " + " ".join(f"{v:.6f}" for v in p))
                        puestos[inst[i][0]] += 1
                        del huecos[i]
                for i in huecos:
                    siguen[inst[i][0]] += 1
            try:
                os.link(img, os.path.join(dest, "images", split, os.path.basename(img)))
            except OSError:
                shutil.copyfile(img, os.path.join(dest, "images", split, os.path.basename(img)))
            with open(os.path.join(dest, "labels", split, stem + ".txt"), "w") as f:
                f.write("\n".join(lineas + nuevas) + "\n")
            n_img += 1
            n_mangos += len(nuevas)
    info = {}
    if os.path.exists(os.path.join(orig, "info.json")):
        with open(os.path.join(orig, "info.json"), encoding="utf-8") as f:
            info = json.load(f)
    info.update(fuente=fuente + "_mango", mangos_añadidos=n_mangos,
                mangos_puestos={nombres[k]: v for k, v in sorted(puestos.items())},
                siguen_sin_mango={nombres[k]: v for k, v in sorted(siguen.items())})
    with open(os.path.join(dest, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(f"✅ {n_img} imágenes, {n_mangos} mangos añadidos → {dest}\n   Revísalo: python revisar.py {dest}")
    if puestos or siguen:
        print(f"   {'clase':16s} {'con mango nuevo':>16s} {'siguen sin':>11s}")
        for k in sorted(set(puestos) | set(siguen)):
            print(f"   {nombres[k]:16s} {puestos[k]:16d} {siguen[k]:11d}")
        print("   (las imágenes con alguna herramienta sin mango las deja fuera unir_datasets.py)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--imagenes", help="carpeta de fotos sin etiquetar → zip para CVAT")
    g.add_argument("--completar-mango", metavar="FUENTE", help="fuente de convertidos/ sin mango")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--dentro", type=float, default=0.8, help="fracción del mango que tiene que caer en la herramienta")
    a = ap.parse_args()
    from ultralytics import YOLO
    modelo = YOLO(a.modelo)
    if a.imagenes:
        para_cvat(modelo, a.imagenes, a.conf, a.imgsz, cargar_config()["clases"])
    else:
        completar_mango(modelo, a.completar_mango, max(a.conf, 0.5), a.imgsz, a.dentro)


if __name__ == "__main__":
    main()
