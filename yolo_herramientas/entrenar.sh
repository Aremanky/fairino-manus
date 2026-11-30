#!/usr/bin/env bash
# Entrena el YOLO de segmentación (herramientas + mango) en la RTX 5080.
#
#   ./yolo_herramientas/entrenar.sh herramientas_v1                 # yolo26s-seg, 150 épocas, 960 px
#   MODELO=yolo26m-seg.pt EPOCAS=200 ./yolo_herramientas/entrenar.sh herramientas_v2
#   BATCH=8 ./yolo_herramientas/entrenar.sh herramientas_v1         # si se queda sin memoria de la GPU
#                          (con yolo26m-seg a 960 px en la RTX 5080 de 16 GB: BATCH=6)
#
# Resultado: runs/segment/<nombre>/weights/best.pt (+ gráficas y matriz de confusión en la misma carpeta).
# Se puede cortar con Ctrl+C y seguir luego con:  REANUDAR=1 ./yolo_herramientas/entrenar.sh <nombre>
# Si la GPU falla a mitad, sigue sola desde la última época (REINTENTOS=5 veces como mucho).
set -euo pipefail
RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$RAIZ"
NOMBRE="${1:?di el nombre del dataset (el de unir_datasets.py --nombre)}"
DATOS="${HERRAMIENTAS_DATOS:-$HOME/datasets_herramientas}"
YAML="$DATOS/yolo/$NOMBRE/$NOMBRE.yaml"
[ -f "$YAML" ] || { echo "❌ No está $YAML: primero  python yolo_herramientas/unir_datasets.py --nombre $NOMBRE"; exit 1; }
source venv_yolo/bin/activate

# Las versiones nuevas de Ultralytics meten un project relativo DENTRO de runs/segment (quedaba en
# runs/segment/runs/segment/<nombre>): con la ruta absoluta queda donde se espera.
# Si quedó algo de antes en la ruta doble, se sube a su sitio.
if [ -d runs/segment/runs/segment ]; then
    for v in runs/segment/runs/segment/*/; do
        [ -d "$v" ] || continue
        [ -e "runs/segment/$(basename "$v")" ] || mv "$v" runs/segment/
    done
    rmdir -p runs/segment/runs/segment 2>/dev/null || true
fi
# Menos fragmentación de la memoria de la GPU (evita muchos «out of memory» con lotes grandes)
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# imgsz 960: los mangos son finos y a ~1 m ocupan pocos píxeles; 640 se queda corto.
# degrees/flipud: la herramienta puede estar en cualquier orientación sobre la mesa.
# overlap_mask=False: IMPRESCINDIBLE. El mango está DENTRO de la herramienta; con True (lo de serie) YOLO junta
# todas las máscaras en una y la herramienta se quedaría con un agujero donde está el mango.
ULTIMO="$RAIZ/runs/segment/$NOMBRE/weights/last.pt"
INICIO=$(date +%s)
reciente() { [ -f "$ULTIMO" ] && [ "$(stat -c %Y "$ULTIMO")" -ge "$INICIO" ]; }   # last.pt de ESTE entrenamiento
set +e
if [ "${REANUDAR:-0}" = 1 ] && [ -f "$ULTIMO" ]; then
    echo "↻ Sigo el entrenamiento cortado desde $ULTIMO"
    yolo segment train resume model="$ULTIMO"
else
    yolo segment train \
        model="${MODELO:-yolo26s-seg.pt}" \
        data="$YAML" \
        epochs="${EPOCAS:-150}" \
        imgsz="${IMGSZ:-960}" \
        batch="${BATCH:-16}" \
        device=0 \
        workers=8 \
        patience=40 \
        cos_lr=True \
        close_mosaic=15 \
        degrees=15 \
        flipud=0.3 \
        overlap_mask=False \
        project="$RAIZ/runs/segment" \
        name="$NOMBRE" \
        exist_ok=True \
        plots=True
fi
rc=$?
# Si la GPU falla a mitad («CUDA error: unspecified launch failure», «out of memory»…), se sigue solo
# desde la última época guardada (last.pt), hasta REINTENTOS veces. Con Ctrl+C (código 130) no.
n=0
[ "${REANUDAR:-0}" = 1 ] && INICIO=0        # reanudando, el last.pt de antes también vale
while [ "$rc" -ne 0 ] && [ "$rc" -ne 130 ] && reciente && [ "$n" -lt "${REINTENTOS:-5}" ]; do
    n=$((n + 1))
    echo
    echo "⚠️  El entrenamiento se ha cortado (código $rc). Reintento $n de ${REINTENTOS:-5} en 30 s, desde la última época…"
    sleep 30
    yolo segment train resume model="$ULTIMO"
    rc=$?
done
set -e
if [ "$rc" -ne 0 ]; then
    echo "❌ El entrenamiento ha fallado (código $rc). Para seguir donde se quedó:"
    echo "   REANUDAR=1 ./yolo_herramientas/entrenar.sh $NOMBRE"
    exit "$rc"
fi

echo
echo "✅ Modelo: runs/segment/$NOMBRE/weights/best.pt"
echo "   Evaluar:  yolo segment val model=runs/segment/$NOMBRE/weights/best.pt data=$YAML imgsz=${IMGSZ:-960}"
