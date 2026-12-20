#!/usr/bin/env bash
# Deja un pod NUEVO listo para las ejecuciones pendientes del informe final (E1 a E5 de
# scripts/laboratorio.py), pasa el humo y lanza el plan completo en tmux.
#
# Reutiliza lo probado:
#   pod/punto6b/preparar.sh  entorno, kernels de Mamba2 y los dos caches (OpenBMI, WBCIC)
#   pod/preparar.sh labram   pesos preentrenados de LaBraM + preflight de VRAM
#
# Todo va al disco del CONTENEDOR ($WS, por defecto /root/ws), nunca a un volumen de red
# (ver pod/avance_7/preparar.sh, incidente del 2026-11-01). Desde el PC, en paralelo:
#     NOMBRE=informe_final DESTINO=results/informe_final/respaldo bash pod/avance_7/bajar.sh <ip> <puerto>
#
# Uso, con el repo subido (bash pod/subir.sh <ip> <puerto>) y el CSV 44+10 copiado:
#     bash /root/ws/tesis/pod/informe_final/preparar.sh            # prepara, humo y lanza todo
#     bash /root/ws/tesis/pod/informe_final/preparar.sh E3 E4      # solo esos trabajos
set -euo pipefail
export WS="${WS:-/root/ws}"
T=$WS/tesis

echo "=== 0  el destino no puede ser un volumen de red ==="
mkdir -p "$WS"
fs=$(stat -f -c %T "$WS")
if [ "$fs" = "fuseblk" ] || [ "$fs" = "fuse" ] || grep -qs " $WS fuse" /proc/mounts; then
    echo "  x $WS es un FUSE de red ($fs). Usa el disco del contenedor (WS=/root/ws)."; exit 1
fi
echo "  ok: $WS en $fs"
if [ -z "${TMUX:-}" ] && tmux has-session -t informe 2>/dev/null; then
    echo "  x ya existe la sesion tmux 'informe'. Si el plan sigue corriendo, no relances."
    echo "    Si termino o fallo:  tmux kill-session -t informe  y vuelve a lanzar este script."
    exit 1
fi

LOGS="$T/results/informe_final/laboratorio"
mkdir -p "$LOGS"
if [ -n "${TMUX:-}" ] && [ "$(tmux display -p '#{window_panes}')" -lt 2 ]; then
    # Panel inferior: las ultimas lineas del log del comando en curso (cada entrenamiento
    # escribe en results/informe_final/laboratorio/<E>.log o <E>_humo.log).
    tmux split-window -d -v -l 40% "watch -t -n 20 'f=\$(ls -t $LOGS/*.log 2>/dev/null | head -1); echo \"== \$f  (\$(date +%H:%M))\"; tail -n 30 \"\$f\" 2>/dev/null | tr \"\\r\" \"\\n\" | tail -n 30'"
fi

echo "=== 1  insumos de E5 que no estan en HF (subir.sh excluye results/) ==="
CSV44="$T/results/punto6b/holdout44/holdout_openbmi_eegmamba.csv"
if ! ls "$T"/checkpoints_pod/punto6b/eegmamba_epochs_cache_ica/all/*.pt >/dev/null 2>&1; then
    echo "  x faltan los pesos 44+10 de EEGMamba en $T/checkpoints_pod/punto6b/"; exit 1
fi
if [ ! -f "$CSV44" ]; then
    echo "  x falta $CSV44. Desde el PC:"
    echo "    ssh -p <puerto> root@<ip> mkdir -p $T/results/punto6b/holdout44"
    echo "    scp -P <puerto> results/punto6b/holdout44/holdout_openbmi_eegmamba.csv root@<ip>:$T/results/punto6b/holdout44/"
    exit 1
fi
echo "  ok"

bash "$T/pod/punto6b/preparar.sh"
bash "$T/pod/preparar.sh" labram
# shellcheck disable=SC1091
source "$WS/env.sh"

echo "=== 2  rutas que espera laboratorio.py ==="
# E5 exige el cache de OpenBMI en la ruta predeterminada del repo: se enlaza alli, y los
# caches derivados (CO + '_mu_fir', etc.) quedan junto a el, en el disco del contenedor.
mkdir -p "$T/data/processed/openbmi"
ln -sfn "$WS/cache/epochs_cache_ica" "$T/data/processed/openbmi/epochs_cache_ica"
VARS="OPENBMI_PROC_ROOT=$T/data/processed/openbmi WBCIC_CACHE=$WS/cache_wbcic/epochs_cache_ica"
python -c "import torch; print('  torch', torch.__version__, '| CUDA', torch.version.cuda)"
df -h "$WS" | tail -1
libre=$(df -BG --output=avail "$WS" | tail -1 | tr -dc '0-9')
[ "$libre" -ge 40 ] || { echo "  x solo ${libre} GB libres: los caches derivados necesitan ~30 GB"; exit 1; }

cd "$T"
SOLO=${1:+--solo $*}
echo "=== 3  comprobacion ==="
env $VARS python scripts/laboratorio.py --comprobar --plan $SOLO | tee "$WS/informe_final_plan.txt"

echo "=== 4  humo (1 sujeto o 1 particion, 2 epocas) ==="
# Si el humo falla no se gasta GPU en el plan completo. Sus filas llevan variante smoke*
# o van a apartado5/prueba_2ep: no envenenan la reanudacion del plan real.
env $VARS python scripts/laboratorio.py --humo $SOLO || {
    echo "  x el humo fallo: revisa results/informe_final/laboratorio/*_humo.log"; exit 1; }
echo "  ok"

echo "=== 5  lanzamiento en tmux ==="
PAQ="$WS/informe_final_resultados.tgz"
LANZAR="set -o pipefail; cd $T && source $WS/env.sh && env $VARS python scripts/laboratorio.py $SOLO 2>&1 | tee -a $WS/informe_final.log"
# Copia de resultados cada 30 min para bajar.sh: se escribe aparte y se renombra, para que
# nunca se baje un paquete a medio escribir.
EMPAQUETAR="while true; do tar czf $PAQ.tmp -C $T results && mv $PAQ.tmp $PAQ; sleep 1800; done"
echo "  Log: $WS/informe_final.log | estado: $LOGS/estado.json | paquete cada 30 min: $PAQ"
if [ -n "${TMUX:-}" ]; then
    # Dentro de la sesion 'informe': el plan corre en este mismo panel.
    tmux new-window -d -n paquete "$EMPAQUETAR"
    eval "$LANZAR"
    echo "=== plan terminado: revisa $LOGS/estado.json (codigo_salida de cada comando) ==="
else
    tmux new-session -d -s informe -x 200 -y 50 "$LANZAR"
    tmux new-window -d -t informe -n paquete "$EMPAQUETAR"
    echo "  Lanzado en tmux (sesion 'informe'):  tmux attach -t informe"
fi
