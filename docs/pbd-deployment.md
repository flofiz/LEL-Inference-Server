# Déploiement de la branche `pbd` — Qwen3.5-2B Distillé (`27B->2B`) 3K non-pruné (`10M + ASE + tables_v4`) BF16

Cette branche déploie le checkpoint de production
`/home/fizainef/Weights/Qwen3.5-2B-17122026-sft-html-rswa2to1-w512-v3072-pbd-distill27b-10m-ase-tables-v6b`
(`4.24 GiB` BF16, **3K non-pruné**, entraînement complet `27B->2B` sur Gold/S3 nettoyés sans ANU/Latour + pages blanches Gold/synthétiques + `10M` normalisé/synthétique + `ASE` + `ASE_overlap_aug` + `tables_v4` avec dégradations scan/transparence/taches, texte vertical `10M` multi-blocs et folios marginaux, **PBD post**, RSWA `w=512`, `FLASH_ATTN` côté ViT,
CUDA Graphs décodeur **`FULL_DECODE_ONLY`**, **`PBD_COALESCE_STEPS=6`** et **MTP3** avec `max_num_seqs = 160`, ou `K=1` à `max_num_seqs = 256`).
Les endpoints et le client de démo restent identiques. `feat/rswa` garde son moteur et sa configuration AR.

## 1. Mettre à jour, installer le fork et télécharger les poids (serveur arrêté)

Depuis la racine du serveur :

```bash
sudo systemctl stop lel
git pull --ff-only
bash scripts/install_vllm_pbd.sh
.venv/bin/python scripts/download_weights.py
```

Pour un premier déploiement depuis une autre branche : `git fetch origin && git switch --track origin/pbd`.
`uv sync` n'est nécessaire qu'en cas de création de venv ou changement de dépendances (toujours l'exécuter **avant** `scripts/install_vllm_pbd.sh`, jamais après).

`scripts/install_vllm_pbd.sh` épingle le fork [`flofiz/vllm`](https://github.com/flofiz/vllm/tree/babf83da392f9206592fa7a295a82ac667005af5)
sur la branche `feat/qwen35-vit-sparse` (`babf83da392f9206592fa7a295a82ac667005af5`), avec checkout par défaut dans `../vllm-pbd` (`VLLM_PBD_DIR` pour surcharger).
Cette révision inclut nativement :
- le chargement `vision_pruning.json` (`pre_prune` 3K) + `vit_sparse.json`,
- les CUDA Graphs décodeur (`CompilationMode.NONE + CUDAGraphMode.FULL_DECODE_ONLY`) + `PBD_COALESCE_STEPS`,
- la propagation `rswa_prefix_lens` pour MTP `K=2/3` (`DraftModelSpeculator._sync_rswa_prefix_lens`),
- le pool multi-thread `_mm_executor` (`VLLM_MM_WORKERS`) quand `mm_processor_cache_gb = 0`.

Si `../vllm-pbd` contenait un ancien checkout patché localement (ex. anciens `--apply-mtp` / `--apply-vision-graph`), exécuter `git -C ../vllm-pbd restore .` avant `bash scripts/install_vllm_pbd.sh`.

`scripts/download_weights.py` télécharge le dépôt privé `Paradoxis/Qwen3.5-2B-17122026-sft-html-rswa2to1-w512-v3072-pbd-distill27b-10m-ase-tables-v6b` vers `/home/fizainef/Weights/Qwen3.5-2B-17122026-sft-html-rswa2to1-w512-v3072-pbd-distill27b-10m-ase-tables-v6b` (configurable via `--dest` ou `HTR_MODEL_PATH`) et vérifie les manifestes requis (`pbd_config.json`, `rswa_training.json`, `box_head_state.pt`, `mtp_weights.safetensors`). Ce modèle est **non-pruné** (`vision_pruning.json` absent).

**Ne pas exécuter `uv sync` après l'installation du fork**, ni utiliser `uv run` sans `--no-sync` : la résolution du dépôt pointe vers la roue PyPI.

## 2. Vérifier puis démarrer

Vérifier `systemctl cat lel` et `server.local.toml` : d'anciens `HTR_MODEL_PATH`, `HTR_CONFIG_PATH` ou `HTR_MTP_TOKENS` peuvent écraser les nouveaux défauts de `server.toml`.

`HTREngine` applique automatiquement (via `os.environ.setdefault`) pour les modèles PBD :
- `VLLM_MM_WORKERS=2`
- `PBD_COALESCE_STEPS=6`
- `QWEN35_VIT_SPARSE_JSON='{"mode":"none","halo_skip_enabled":false}'` (désactive `Halo-Skip` tout en gardant `pre_prune` actif)

Ces variables restent surchargeables dans `/etc/systemd/system/lel.service` si besoin.

```bash
PYTHONPATH=src .venv/bin/python -m inference.pbd_runtime --check-mtp
uv run --no-sync --with pytest pytest tests/test_server_config.py tests/test_rswa_policy.py tests/test_preprocessing.py tests/test_pbd_tsv.py -v
uv run --no-sync --with pytest pytest tests/test_rswa_kernel.py -v

HTR_MTP_TOKENS=3 \
HTR_RSWA_TEST_MODEL=/home/fizainef/Weights/Qwen3.5-2B-17122026-sft-html-rswa2to1-w512-v3072-pbd-distill27b-10m-ase-tables-v6b \
uv run --no-sync --with pytest pytest tests/test_rswa_checkpoint.py -v -s \
  --image-path ../FRAD021_B_012126_00013.jpg

sudo systemctl start lel
journalctl -u lel -n 100 --no-pager
```

Logs attendus au démarrage :
- `Auto-detected PBD checkpoint; switched architecture to PBDQwen35ForConditionalGeneration`
- `PBD: using CompilationMode.NONE + CUDAGraphMode.FULL_DECODE_ONLY`
- `RSWA ready` avec `'pbd': True`, `'mtp_tokens': 3`, `'vision_backend': 'FLASH_ATTN'`, `'vision_cuda_graph': False`

Tests HTTP rapides :

```bash
curl -fsS http://127.0.0.1:8000/model_info
curl --fail-with-body -sS -F 'image=@../FRAD021_10M106_05_0004.jpg' \
  http://127.0.0.1:8000/transcribe/html -o transcription-pbd.json
curl -N --fail-with-body -sS -F 'image=@../FRAD021_10M106_05_0004.jpg' \
  http://127.0.0.1:8000/transcribe/html/stream
uv run --no-sync --with pytest pytest tests/test_transcribe.py -v \
  --base-url http://127.0.0.1:8000 --image-path ../FRAD021_B_012126_00013.jpg
```

## 3. Choix `mtp_tokens = 3` vs `mtp_tokens = 1` (et A40 48 Go)

- **`mtp_tokens = 3` + `max_num_seqs = 160` (défaut dans `server.toml`) :** vitesse MTP3 (`0` préemption, `< 44 GiB` sur A40 ECC `46 068 MiB`), avec `v4` (`14/12/2026`) : pages blanches `48/48`, `C_03005` `10/10`, `403p` `macro_f1=0.8514 / civil=716/720`, `ASE COMPLET` `12/15` (`0.9976 F1`). Sans `pre_prune`, monter jusqu'à `c=256` en `K=3` saturerait le KV cache A40 (`99.95%`, `6` préemptions, `46.2 GiB`), d'où le plafond `160`.
- **`mtp_tokens = 1` + `max_num_seqs = 256` :** tient largement sur A40 ECC jusqu'à **`c=256`** (`< 40 GiB` VRAM, `0` préemption), avec `403p` CER `0.0665` (`avg_iou=0.8157`, `macro_f1=0.8534`, `stop 401/403`).

Pour ajuster localement sans toucher à `server.toml`, créer `server.local.toml` :

```toml
[engine]
mtp_tokens = 1
max_num_seqs = 256
```

## 4. Prétraitement des images (`3K` sans ré-encodage JPEG)

`server.toml` et `image_config.py` utilisent `patch_size = 32` et `max_patches = 3072` (`processor_config.json` `longest_edge = 3145728`).
`preprocessing.get_inputs` transmet directement le recadrage PIL RGB redimensionné à vLLM sans ré-encodage/décodage JPEG intermédiaire.
