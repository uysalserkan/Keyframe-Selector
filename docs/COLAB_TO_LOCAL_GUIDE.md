# AKFS — Colab Group 3 Notebook Adımlarını Local GPU'da Çalıştırma Rehberi

Bu rehber, `notebooks/group3_controlled_benchmark.ipynb` içindeki **Cell 1 → Cell 8** adımlarının tamamını Google Colab/Drive olmadan, yerel **RTX 5070 Ti + `uv`** ortamında birebir çalıştırman için hazırlanmıştır.

---

## Colab ↔ Local Birebir Eşleme

| Colab Hücresi | Colab'daki İşlem | Local (`RTX 5070 Ti` + `uv`) Karşılığı |
|---|---|---|
| **Cell 1** | Drive bağlama + `nvidia-smi` + `df -h` | Doğrudan yerel diskte `nvidia-smi`, `nvcc --version`, `df -h .` |
| **Cell 2** | `apt install colmap` + PyTorch + 3DGS submodule derleme | `uv sync --extra gs3d` + `downstream_colmap_3dgs.py --setup-3dgs` |
| **Cell 3** | `git pull` + `patch_gaussian_splatting_reader` | `git pull --ff-only` (`--setup-3dgs` yamayı da otomatik uygular) |
| **Cell 4** | Opsiyonel `Train` sahnesi indirme | `raws/` altına ham sahne klasörlerini yerleştirme |
| **Cell 5** | Sahne haritası, `K=200`, `1000` max kare, `40` test, `30000` iter | Kabuk değişkenleri (`METHODS`, `FIXED_K=200`, `DATA_DEVICE=auto`, vb.) |
| **Cell 6** | 1-sahne duman testi (`Francis` / `proposed`) | `protocol_runner.py` + `downstream_colmap_3dgs.py --only-runs` |
| **Cell 7** | 7 sahnelik tam resumable döngü | `for` döngüsü + `--skip-existing` (kesintide kaldığı yerden devam eder) |
| **Cell 8** | LaTeX tablo üretimi + özet yazdırma | `generate_latex_tables.py` + `evidence-index.json` özet scripti |

---

## Cell 1 Karşılığı — Donanım, CUDA ve Disk Kontrolü

Depo kök dizinine geçip GPU, CUDA 13.0 ve boş disk alanını kontrol et (7 sahne için ~50–80 GB boş alan yeterlidir):

```bash
cd /path/to/Keyframe-Selector
nvidia-smi
nvcc --version
colmap -h | head -n 5
df -h .
```

*(CUDA Toolkit Linux'ta farklı bir yoldaysa önce `export CUDA_HOME=/usr/local/cuda-13.0` ve `export PATH="$CUDA_HOME/bin:$PATH"` ekle.)*

---

## Cell 2 & Cell 3 Karşılığı — `uv` Kurulumu, 3DGS Yamaları ve CUDA Eklenti Derlemesi

1. Repoyu güncelle ve `uv` ortamını senkronize et (`torch 2.14.1+cu130`, `plyfile`, `lpips`, `ninja`):

```bash
git pull --ff-only
uv sync --extra gs3d
```

2. Resmi `gaussian-splatting` reposu henüz yerelde yoksa klonla:

```bash
git clone https://github.com/graphdeco-inria/gaussian-splatting --recursive ../gaussian-splatting
```

3. Tek komutla hem `dataset_readers.py` ortak-test yamasını hem de CUDA 13 / `sm_120` uyumlu `diff-gaussian-rasterization`, `simple-knn` ve `fused-ssim` kurulumunu yap:

```bash
uv run python experiments/downstream_colmap_3dgs.py \
  --setup-3dgs \
  --gs-repo ../gaussian-splatting
```

4. Tüm paket ve CUDA eklentilerini doğrula:

```bash
uv run python -c "
import torch, numpy, cv2, plyfile, lpips, diff_gaussian_rasterization, simple_knn, fused_ssim
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(),
      'gpu:', torch.cuda.get_device_name(0), 'cap:', torch.cuda.get_device_capability(0))
"
```

---

## Cell 4 Karşılığı — Ham Sahne Verilerini (`raws/`) Hazırlama

Colab'da `/content/drive/MyDrive/Keyframe-Selector/selected-frames/raw/` altında duran sahnelerin yerel karşılığı `raws/` klasörüdür:

```text
Keyframe-Selector/raws/
├── family/
├── francis/
├── horse/
├── lighthouse/
├── m60/
├── panther/
├── playground/
└── train/        # opsiyonel 8. sahne
```

Elinde olmayan sahneleri Google Drive `selected-frames/raw/` (`1QX6T7lOp8uN7dbis8pxsQ8hYdD6rSiUy`) klasöründen indirip `raws/<sahne>` altına koy. İstersen 8. sahne olan `Train` için Colab Cell 4'teki arşivi doğrudan yerelde de indirebilirsin:

```bash
mkdir -p local_work/train_extract raws/train
wget -c -O local_work/Train_raw.zip "https://storage.googleapis.com/tanksandtemples/intermediate/Train.zip"
unzip -q -o local_work/Train_raw.zip -d local_work/train_extract
# Çıkan kareleri raws/train/ altına kopyala
```

---

## Cell 5 Karşılığı — Ortak Deney Parametreleri

Aşağıdaki değişkenleri bir kez terminal oturumunda tanımla (Colab Cell 5 ile birebir aynı):

```bash
export GS_REPO="../gaussian-splatting"
export EVIDENCE_DIR="evidence_v2"
export WORK_ROOT="local_work/runs"
export METHODS="uniform,kmeans_pca,fixed_dpp,proposed"
export FIXED_K=200
export CANONICAL_MAX_FRAMES=1000
export MAX_TEST_FRAMES=40
export GS_ITERATIONS=30000
export DATA_DEVICE="auto"
export SEED=42
```

*(Group 4 ablasyonları için: `METHODS="uniform,kmeans_pca,fixed_dpp,geometry_baseline,proposed"` yapıp `protocol_runner.py` komutuna `--include-ablations` ekleyebilirsin.)*

---

## Cell 6 Karşılığı — 1-Sahne Duman Testi (`Francis`)

Tüm döngüyü başlatmadan önce tek sahne + tek yöntem (`Francis/proposed/adaptive_matched/42`) ile tüm hattın (Selection → COLMAP → Test Registration → 3DGS → Metrics) sorunsuz çalıştığını doğrula:

```bash
uv run python experiments/protocol_runner.py \
  --scene Francis \
  --frame-dir raws/francis \
  --evidence-root "$EVIDENCE_DIR" \
  --fixed-k "$FIXED_K" \
  --seed "$SEED" \
  --canonical-max-frames "$CANONICAL_MAX_FRAMES" \
  --max-test-frames "$MAX_TEST_FRAMES" \
  --methods proposed \
  --skip-existing

uv run python experiments/downstream_colmap_3dgs.py \
  --evidence-root "$EVIDENCE_DIR" \
  --frame-dir raws/francis \
  --scene Francis \
  --gs-repo "$GS_REPO" \
  --work-root "$WORK_ROOT" \
  --iterations "$GS_ITERATIONS" \
  --data-device "$DATA_DEVICE" \
  --only-runs "Francis/proposed/adaptive_matched/$SEED"
```

---

## Cell 7 Karşılığı — Tam Benchmark Döngüsü (7 Sahne, Kesintide Kaldığı Yerden Devam Eder)

Duman testi başarılı olduktan sonra tüm sahneler için tam döngüyü çalıştır. Her koşu bittiğinde `evidence_v2/` güncellenir ve `local_work/runs/` altındaki geçici çalışma klasörü otomatik temizlenir; yarıda kesilirse aynı komutu yeniden çalıştırmak tamamlanmış koşuları otomatik atlar (`--skip-existing` ve `skip_completed=True`):

```bash
for pair in \
  "Family:family" \
  "Francis:francis" \
  "Horse:horse" \
  "Lighthouse:lighthouse" \
  "M60:m60" \
  "Panther:panther" \
  "Playground:playground"; do

  scene="${pair%%:*}"
  dir="${pair##*:}"
  if [ ! -d "raws/$dir" ]; then
    echo "[SKIP] Eksik klasör: raws/$dir"
    continue
  fi

  echo "================ $scene ================"
  uv run python experiments/protocol_runner.py \
    --scene "$scene" \
    --frame-dir "raws/$dir" \
    --evidence-root "$EVIDENCE_DIR" \
    --fixed-k "$FIXED_K" \
    --seed "$SEED" \
    --canonical-max-frames "$CANONICAL_MAX_FRAMES" \
    --max-test-frames "$MAX_TEST_FRAMES" \
    --methods "$METHODS" \
    --skip-existing

  uv run python experiments/downstream_colmap_3dgs.py \
    --evidence-root "$EVIDENCE_DIR" \
    --frame-dir "raws/$dir" \
    --scene "$scene" \
    --gs-repo "$GS_REPO" \
    --work-root "$WORK_ROOT" \
    --iterations "$GS_ITERATIONS" \
    --data-device "$DATA_DEVICE"
done
```

*(Opsiyonel: `raws/train` 1000+ kareli tam arşivle doldurulduysa döngü listesine `"Train:train"` ekleyebilirsin. Başarısız olmuş bir koşuyu yeniden denemek için `downstream_colmap_3dgs.py` komutuna `--retry-failed` ekleyebilirsin.)*

---

## Cell 8 Karşılığı — LaTeX Tablolarını Üretme ve Sonuç Özetini Yazdırma

Tüm sahneler tamamlandığında SHA-256 doğrulamalı LaTeX tablolarını üret ve Colab Cell 8'deki özet tabloyu terminalde yazdır:

```bash
uv run python experiments/generate_latex_tables.py \
  --evidence-root "$EVIDENCE_DIR" \
  --output-dir "$EVIDENCE_DIR/generated_tables"

uv run python - <<'PY'
import json
from pathlib import Path

ev = Path("evidence_v2")
idx = json.loads((ev / "evidence-index.json").read_text(encoding="utf-8"))
print(f"Total verified runs in evidence-index.json: {len(idx.get('runs', {}))}")
for run_id, meta in sorted(idx.get("runs", {}).items()):
    met_path = ev / "metrics" / f"{run_id}.json"
    ds = json.loads(met_path.read_text(encoding="utf-8")).get("downstream_colmap_3dgs", {}) if met_path.exists() else {}
    tm = ds.get("test_metrics", {})
    print(
        f"{run_id:45s} | status={meta['status']:10s} | K={meta['selected_frames']:3d} "
        f"| PSNR={tm.get('psnr')} | SSIM={tm.get('ssim')} | LPIPS={tm.get('lpips')} | L1={tm.get('l1')}"
    )
PY
```

Üretilen tablolar `evidence_v2/generated_tables/` altında hazır olur:
- `fixed_budget.tex`
- `adaptive_budget.tex`
- `ablations.tex`
- `efficiency.tex`
- `failures.tex`
