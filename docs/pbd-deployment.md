# Déploiement de la branche `pbd` — premier essai A40

Cette branche teste le checkpoint local
`/home/fizainef/Weights/Qwen3.5-4B-25112026-sft-html-rswa-pbd-w512` en **PBD post**,
RSWA, BF16 et **MTP3**. Les endpoints et le client de démo restent les mêmes.
`feat/rswa` garde son moteur et sa configuration AR.

## 1. Installer le fork, serveur arrêté

Depuis la racine du serveur, pour le premier passage :

```bash
git fetch origin
git switch --track origin/pbd
sudo systemctl stop lel
uv sync
bash scripts/install_vllm_pbd.sh
```

Si la branche locale `pbd` existe déjà, utiliser `git switch pbd` puis
`git pull --ff-only` au lieu de `git switch --track`. Sur un venv déjà
synchronisé, `uv sync` n'est nécessaire que pour installer/réparer les
dépendances. `bash scripts/install_vllm_pbd.sh` est prévu pour Linux x86-64
avec PyTorch `2.14.0+cu130`.

L'installateur épingle le fork [`flofiz/vllm`](https://github.com/flofiz/vllm/tree/ffe16470d144997cf25e6734c37e253990d8692a)
sur `ffe16470d144997cf25e6734c37e253990d8692a`, avec checkout par défaut dans
`../vllm-pbd` (`VLLM_PBD_DIR` permet de choisir un autre chemin absolu).
Il réutilise les extensions CUDA de la roue Linux x86-64 officielle
`0.34.0`, téléchargée et vérifiée par SHA256. Il installe le fork en editable
avec la version locale `0.34.0+lel.pbd`, sans compilation CUDA. Un checkout
existant à une autre révision n'est ni changé ni écrasé.
L'installateur applique aussi le patch Python MTP3 décrit ci-dessous.
Si le fork editable est déjà installé, il suffit d'appliquer le patch
directement (section 3), sans réinstaller ni relancer `uv sync`.

L'installation editable utilise `uv --no-config` pour ne pas hériter
du `match-runtime = true` du projet : vLLM génère ses métadonnées de build
dynamiquement et `uv` ne peut pas y résoudre cet appariement. Le build
sans isolation utilise le PyTorch CUDA déjà présent et vérifié dans `.venv`.

**Ne pas exécuter `uv sync` après l'installation du fork**, ni utiliser
`uv run` sans `--no-sync` : la résolution du dépôt pointe toujours vers la
roue PyPI. Si elle a repris la place du fork, relancer l'installateur. Ne pas
appliquer le patch AR `rswa_patch.py --apply` dans cet environnement PBD :
le fork implémente déjà la promotion RSWA et le masque Triton anti-NaN.
La variante AR `pruned` n'est pas utilisée dans ce fork.

## 2. Vérifier puis démarrer

Vérifier `systemctl cat lel` et `server.local.toml` : d'anciens
`HTR_MODEL_PATH`, `HTR_CONFIG_PATH` ou `HTR_MTP_TOKENS` peuvent écraser les
nouveaux défauts. Le lancement doit viser le bon checkpoint et **K=3**.
Ne pas ajouter `rswa_window` à la racine de `config.json`.

```bash
PYTHONPATH=src .venv/bin/python -m inference.pbd_runtime --check-mtp
uv run --no-sync --with pytest pytest tests/test_rswa_kernel.py -v

HTR_MTP_TOKENS=3 \
HTR_RSWA_TEST_MODEL=/home/fizainef/Weights/Qwen3.5-4B-25112026-sft-html-rswa-pbd-w512 \
uv run --no-sync --with pytest pytest tests/test_rswa_checkpoint.py -v -s \
  --image-path ../FRAD021_B_012126_00013.jpg

sudo systemctl start lel
journalctl -u lel -n 100 --no-pager
```

Attendus : le test checkpoint produit du HTML avec des `coord` et sans
`<|box_start|>`, et `RSWA ready` annonce `pbd: True`, `mtp_tokens: 3` et la
fenêtre du manifeste. En démarrage de test au premier plan, utiliser
`.venv/bin/python src/main.py` sans `uv run`.

```bash
curl -fsS http://127.0.0.1:8000/model_info
curl --fail-with-body -sS -F 'image=@../FRAD021_10M106_05_0004.jpg' \
  http://127.0.0.1:8000/transcribe/html -o transcription-pbd.json
curl -N --fail-with-body -sS -F 'image=@../FRAD021_10M106_05_0004.jpg' \
  http://127.0.0.1:8000/transcribe/html/stream
uv run --no-sync --with pytest pytest tests/test_transcribe.py -v \
  --base-url http://127.0.0.1:8000 --image-path ../FRAD021_B_012126_00013.jpg
```

Contrôler `coord="x1,y1,x2,y2,a"` en HTML, le placement des segments dans
`/demo`, la fin naturelle de chaque fragment et l'absence de marqueur brut.
Le TSV accepte `œ` et n'utilise pas la regex Latin-1 en PBD. Les prompts
`[FORMAT:html_box]` et `[FORMAT:tsv_box]` reprennent le contrat du guide
fourni ; le JSON d'entraînement cité n'était pas présent dans ce checkout.
Les prompts sont modifiables dans `src/templates/tasks/HTML.py` et `HTR.py`.

## 3. Passer à MTP3 avec un fork déjà installé

Le fork épinglé garde la longueur du préfixe au premier forward du draft
mais pas lors de la reconstruction aux étapes suivantes. Serveur arrêté :

```bash
PYTHONPATH=src .venv/bin/python -m inference.pbd_runtime --apply-mtp
PYTHONPATH=src .venv/bin/python -m inference.pbd_runtime --check-mtp
HTR_MTP_TOKENS=3 \
HTR_RSWA_TEST_MODEL=/home/fizainef/Weights/Qwen3.5-4B-25112026-sft-html-rswa-pbd-w512 \
uv run --no-sync --with pytest pytest tests/test_rswa_checkpoint.py -v -s \
  --image-path ../FRAD021_10M106_05_0004.jpg
```

`--apply-mtp` ne touche qu'aux deux sources Python de la copie editable
locale, avec validation SHA256 avant/après. Il ne pousse rien dans le fork.
Après validation sur l'A40, retirer toute surcharge de `mtp_tokens` ou de
`HTR_MTP_TOKENS` qui force encore `1`. En cas de problème, `1` permet de
revenir à MTP1 sans enlever le patch.

Le serveur vérifie les architectures PBD target/draft et le mode `post` avec
fermetures forcées. Les plages bidirectionnelles des slots ne sont autorisées
que pour PBD ; le garde vérifie encore que la fenêtre et le préfixe RSWA sont
présents. Une incompatibilité ne bascule pas en attention complète.

## 4. Régler le prétraitement des images

Les routes HTML et TSV (streaming compris) utilisent les valeurs de
`server.toml`. Pour les surcharger, ajouter les champs voulus dans
`server.local.toml`, puis redémarrer le serveur :

```toml
[preprocessing]
patch_size = 32
max_patches = 2000
```

`patch_size` est le pas de redimensionnement en pixels, pas la taille native
des patches du modèle. Garder `32` pour Qwen3.5 ; réduire `max_patches` pour
diminuer la résolution maximale. Le budget s'applique à chaque image ou
demi-page avant le traitement interne de vLLM.

## 5. Tester FlashAttention et CUDA Graph sur le ViT (expérimental)

Mesurer trois variantes sur les mêmes scans, à MTP, résolution et budget
de batch constants. Conserver un résultat HTML de référence pour vérifier
le texte et les coordonnées. La branche conserve SDPA et le mode eager
par défaut ; cette procédure ne concerne que PBD BF16.

1. **Référence :** `mm_encoder_attn_backend = "TORCH_SDPA"` et
   `vision_cuda_graph = false`.
2. **FlashAttention seul :** dans la table `[engine]` de `server.local.toml`,
   définir `mm_encoder_attn_backend = "FLASH_ATTN"` et
   `vision_cuda_graph = false`, puis redémarrer `lel`. `RSWA ready` doit
   annoncer `vision_backend: FLASH_ATTN`, avec la version effective
   (FA2 attendue sur l'A40). Aucun patch du fork n'est nécessaire.
3. **FlashAttention + CUDA Graph vision :** arrêter le serveur et appliquer
   le patch Python contrôlé par SHA256, sans `uv sync` ni recompilation :

   ```bash
   sudo systemctl stop lel
   PYTHONPATH=src .venv/bin/python -m inference.pbd_runtime --apply-vision-graph
   ```

   En gardant `mm_encoder_attn_backend = "FLASH_ATTN"`, définir
   `vision_cuda_graph = true` puis démarrer `lel`. Le patch du fork permet de
   désactiver le verrou global `enforce_eager` uniquement avec
   `compilation_config.mode=NONE` et `cudagraph_mode=NONE`. Le texte et le draft
   restent en Triton RSWA, sans CUDA Graph ni `torch.compile`.

Pour la troisième variante, `RSWA ready` doit indiquer
`vision_cuda_graph: True`, et le premier rejeu effectif doit produire la
ligne `RSWA vision CUDA graph replay` dans les logs du worker. Une capture
réussie ne garantit pas de rejeu pour tous les batchs : ceux qui dépassent
les budgets capturés (2 048, 4 096 ou 8 192 tokens visuels, 8 images max.)
restent eager. Les graphes consomment de la VRAM : surveiller le KV cache
et les préemptions en plus du TTFT et du débit. En cas d'OOM, d'échec de
capture ou d'anomalie OCR, remettre `vision_cuda_graph = false` et
redémarrer ; le patch peut rester dans le fork. Revenir à `TORCH_SDPA`
pour restaurer la référence.

### Rapport de diagnostic (sans collecte manuelle des logs)

Dans la section `[engine]` de `server.local.toml`, activer temporairement
`benchmark_diagnostics = true`, redémarrer `lel`, puis exécuter sur l'A40,
sans autre charge :

```bash
scans=(../Experiment_data/*.jpg)
.venv/bin/python scripts/benchmark_html_http.py --fixed-lot --warmup --diagnostics \
  --image "${scans[@]:0:43}" --levels 8 43 --output pbd-diagnostic.json
```

`--warmup` lance une vague non mesurée à la concurrence de chaque palier.
Le JSON contient les chronos vLLM par fragment (file, prefill, décodage,
tokens, préemptions), les stats MTP si disponibles et le delta des
hits/misses CUDA Graph du worker, hors échauffement.

Pour profiler séparément la vision, ajouter aussi
`enable_mm_processor_stats = true` et redémarrer. Le chrono vLLM synchronise
le GPU autour du forward visuel et répartit ce temps entre les requêtes
du batch. Cette mesure peut perturber les perfs : comparer les variantes
avec le même réglage, et conserver les mesures de débit avec le profilage
désactivé. Ne pas soustraire ce chrono du p95 prefill, qui inclut aussi la
planification. Désactiver les deux réglages temporaires après les essais.

## 6. Revenir à la branche AR

Arrêter le service, basculer vers `feat/rswa`, réinstaller vLLM stock dans
le venv avec `uv sync --reinstall-package vllm`, puis réappliquer le patch
AR choisi avec `src/inference/rswa_patch.py`. Retirer ou corriger toute
surcharge de chemin/MTP propre à PBD avant le redémarrage. Un `git switch`
seul ne remet pas le venv dans son ancien état.
