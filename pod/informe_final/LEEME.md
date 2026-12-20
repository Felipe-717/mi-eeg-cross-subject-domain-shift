# Pod del informe final (E1 a E5)

Ejecuta en RunPod lo que `scripts/laboratorio.py` tenía previsto para el laboratorio DSP: E1 (FIR, EEGNet), E2 y E3 (cinco particiones, cuatro arquitecturas), E4 (mu+beta, LaBraM y EEGMamba) y E5 (robustez e interpretabilidad de EEGMamba).

## 1. Crear el pod

- GPU: A40 (48 GB).
- Plantilla: RunPod PyTorch con torch 2.9.1 (Linux, CUDA 12.x).
- Sin volumen de red. Disco del contenedor de 100 GB o más.
- Clave SSH pública cargada en la cuenta de RunPod.

Estimado: unas 33 h de A40 (unos 22 USD a 0.65 USD/h). E1 y E4 vienen de tiempos medidos; E2, E3 y E5 son estimaciones.

## 2. Subir el repo y el CSV de E5 (desde el PC, Git Bash)

```bash
SSH_KEY=~/.ssh/id_ed25519 bash pod/subir.sh <ip> <puerto>
ssh -i ~/.ssh/id_ed25519 -p <puerto> root@<ip> mkdir -p /root/ws/tesis/results/punto6b/holdout44
scp -i ~/.ssh/id_ed25519 -P <puerto> results/punto6b/holdout44/holdout_openbmi_eegmamba.csv root@<ip>:/root/ws/tesis/results/punto6b/holdout44/
```

`subir.sh` excluye `results/` a propósito (los CSV de otra máquina rompen la reanudación); el único CSV que viaja es el que E5 necesita. Los pesos 44+10 de EEGMamba (`checkpoints_pod/`, 0.33 GB) sí viajan con el repo.

## 3. Preparar y lanzar (en el pod)

```bash
ssh -i ~/.ssh/id_ed25519 -p <puerto> root@<ip>
bash /root/ws/tesis/pod/informe_final/preparar.sh
```

El script instala el entorno, compila los kernels de Mamba2, descarga y verifica los dos caches y los pesos de LaBraM, comprueba, pasa el humo y, solo si todo sale bien, lanza el plan completo en la sesión de tmux `informe`. Si se corta, relanzarlo reanuda: cada entrenamiento salta lo que ya tiene en su CSV.

Seguimiento: `tmux attach -t informe`, `tail -f /root/ws/informe_final.log`, `results/informe_final/laboratorio/estado.json`.

## 4. Respaldo continuo (desde el PC, en otra terminal)

```bash
NOMBRE=informe_final DESTINO=results/informe_final/respaldo bash pod/avance_7/bajar.sh <ip> <puerto>
```

Baja cada 30 min `/root/ws/informe_final_resultados.tgz` (todo `results/` del pod).

## 5. Al terminar

1. Comprobar en `estado.json` que todos los comandos terminaron con `codigo_salida` 0.
2. Bajar el último paquete y el log.
3. Destruir el pod (el disco del contenedor se cobra mientras exista).
