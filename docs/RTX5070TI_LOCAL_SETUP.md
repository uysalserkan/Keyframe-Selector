# AKFS — RTX 5070 Ti (Blackwell `sm_120`, 16 GB) + `uv` Yerel Kurulum ve Çalıştırma Rehberi

Bu rehber, **NVIDIA GeForce RTX 5070 Ti** (Blackwell `sm_120`, 16 GB GDDR7) üzerinde **Keyframe-Selector (AKFS)** + **COLMAP** + **Resmi Inria 3D Gaussian Splatting** hattının tamamını `uv` ile en yüksek performans ve sıfır OOM riskiyle çalıştırmak için hazırlanmıştır.

---

## 1. RTX 5070 Ti Uyumluluk ve Optimizasyon Özeti

| Bileşen | RTX 5070 Ti Gereksinimi / Optimizasyonu | Proje Durumu |
|---|---|---|
| **PyTorch + CUDA** | Blackwell (`sm_120`) için CUDA 12.8+ / **13.0 (`cu130`)** gerekir | `pyproject.toml` & `uv.lock` doğrudan `torch 2.14.1+cu130` + `torchvision 0.29.1+cu130` (Linux & Windows) sabitler. |
| **16 GB VRAM Koruması** | 200+40 adet 1080p kare GPU VRAM'e yüklenirse 3DGS densification aşamasında OOM riski doğar | `downstream_colmap_3dgs.py` (`--data-device auto`) 32 GB altı GPU'larda otomatik `--data_device cpu` seçer; tüm 16 GB GDDR7 Gaussian eğitimine ayrılır. |
| **3DGS CUDA Eklentileri** | `diff-gaussian-rasterization`, `simple-knn`, `fused-ssim` için `TORCH_CUDA_ARCH_LIST=12.0`, `<cstdint>`, `.data_ptr<T>()`, `ninja` gerekir | `uv sync --extra gs3d` + `--setup-3dgs` tek komutla yamayı uygular, `TORCH_CUDA_ARCH_LIST=12.0` ve paralel `ninja` ile derler. |
| **DINOv2 / DINOv3 Çıkarımı** | Blackwell TF32 ve native BF16 Tensor Core'ları | `protocol_runner.py` (`inference_mode` + TF32) ve `dinov3_encoder.py` (native `bfloat16` autocast) optimize edildi. |
| **COLMAP GPU SIFT** | COLMAP 3.x ve 4.x (`--FeatureExtraction.use_gpu` / `--SiftExtraction.use_gpu`) | `detect_colmap_gpu_flags()` kurulu COLMAP sürümünü otomatik algılayıp GPU SIFT + GPU matching kullanır. |

---

## 2. Adım 1 — Sistem Önkoşulları (Linux / Windows)

1. **NVIDIA Sürücüsü:** RTX 5070 Ti için güncel Blackwell sürücüsü (`>= 570.x`).
2. **CUDA 13.0 Toolkit:** `nvcc --version` çıktısı `13.0` göstermeli (`torch 2.14.1+cu130` ile aynı major sürüm). Ubuntu/WSL2 varsayılan `apt install nvidia-cuda-toolkit` paketi CUDA 12.0 kurar ve `sm_120` derleyemez; WSL2 Ubuntu'da resmi CUDA 13.0 toolkit kurulumu için:
   - **Linux / WSL2 Ubuntu:**
     ```bash
     wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
     sudo dpkg -i cuda-keyring_1.1-1_all.deb
     sudo apt-get update
     sudo apt-get install -y cuda-toolkit-13-0

     export CUDA_HOME=/usr/local/cuda-13.0
     export PATH="$CUDA_HOME/bin:$PATH"
     export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
     nvcc --version
     ```
   - **Windows (PowerShell):** Visual Studio Build Tools (C++ workload) kurulu olmalı ve:
     ```powershell
     $env:CUDA_HOME = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"
     ```
3. **COLMAP:**
   - Ubuntu/Debian: `sudo apt-get update && sudo apt-get install -y colmap xvfb`
   - Windows: Resmi COLMAP CUDA binary paketini indirip `PATH`'e ekle.
4. **`uv` Paket Yöneticisi:**
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

---

## 3. Adım 2 — `uv` Ortamı ve 3DGS CUDA Eklentilerinin Kurulumu

### 3.1 Python Ortamını Senkronize Et (`cu130` + `plyfile` + `lpips` + `ninja`)

```bash
cd /path/to/Keyframe-Selector
uv sync --extra gs3d
```

RTX 5070 Ti + CUDA 13.0 + `sm_120` doğrulaması:

```bash
uv run python -c "import torch, plyfile, lpips, cv2; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'gpu:', torch.cuda.get_device_name(0), 'cap:', torch.cuda.get_device_capability(0))"
```

Beklenen çıktı: `torch: 2.14.1+cu130 cuda: True gpu: NVIDIA GeForce RTX 5070 Ti cap: (12, 0)`.

### 3.2 Resmi `gaussian-splatting` Submodüllerini Tek Komutla Yamala ve Derle

```bash
# Eğer henüz yoksa resmi 3DGS deposunu klonla:
# git clone https://github.com/graphdeco-inria/gaussian-splatting --recursive

uv run python experiments/downstream_colmap_3dgs.py \
  --setup-3dgs \
  --gs-repo /path/to/gaussian-splatting
```

Bu komut otomatik olarak:
- `dataset_readers.py` ortak test yamalarını uygular,
- `diff-gaussian-rasterization` için CUDA 13 / PyTorch 2.14 (`<cstdint>` + `.data_ptr<T>()`) yamasını uygular,
- `TORCH_CUDA_ARCH_LIST=12.0` (native Blackwell SASS) ve `MAX_JOBS` ayarlayarak `uv pip install --no-build-isolation --no-deps` ile `diff-gaussian-rasterization`, `simple-knn` ve `fused-ssim` paketlerini `.venv` içine kurar.

Derlemeyi doğrula:

```bash
uv run python -c "import diff_gaussian_rasterization, simple_knn, fused_ssim; print('3DGS_EXTENSIONS_OK')"
```

---

## 4. Adım 3 — Group 3 Kontrollü Deney Hattını Çalıştır

### 4.1 Tek Sahne Duman Testi (`Francis`, `proposed` / `adaptive_matched`)

```bash
uv run python experiments/protocol_runner.py \
  --scene Francis \
  --frame-dir raws/francis \
  --evidence-root evidence_v2 \
  --fixed-k 200 \
  --seed 42 \
  --canonical-max-frames 1000 \
  --max-test-frames 40 \
  --methods proposed \
  --skip-existing

uv run python experiments/downstream_colmap_3dgs.py \
  --evidence-root evidence_v2 \
  --frame-dir raws/francis \
  --scene Francis \
  --gs-repo /path/to/gaussian-splatting \
  --work-root local_work/runs \
  --iterations 30000 \
  --data-device auto \
  --only-runs "Francis/proposed/adaptive_matched/42"
```

### 4.2 Tüm 7 Sahne İçin Tam Benchmark Döngüsü (Kesintide Kaldığı Yerden Devam Eder)

```bash
GS_REPO="/path/to/gaussian-splatting"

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
  [ -d "raws/$dir" ] || { echo "[SKIP] raws/$dir yok"; continue; }

  echo "================ $scene ================"
  uv run python experiments/protocol_runner.py \
    --scene "$scene" \
    --frame-dir "raws/$dir" \
    --evidence-root evidence_v2 \
    --fixed-k 200 \
    --seed 42 \
    --canonical-max-frames 1000 \
    --max-test-frames 40 \
    --methods "uniform,kmeans_pca,fixed_dpp,proposed" \
    --skip-existing

  uv run python experiments/downstream_colmap_3dgs.py \
    --evidence-root evidence_v2 \
    --frame-dir "raws/$dir" \
    --scene "$scene" \
    --gs-repo "$GS_REPO" \
    --work-root local_work/runs \
    --iterations 30000 \
    --data-device auto
done
```

### 4.3 SHA-256 Doğrulamalı LaTeX Tablolarını Üret

```bash
uv run python experiments/generate_latex_tables.py \
  --evidence-root evidence_v2 \
  --output-dir evidence_v2/generated_tables
```

---

## 5. RTX 5070 Ti Tahmini Süre Tablosu (30.000 İterasyon)

| İşlem | Tek Koşu (`K=200`) | Tek Sahne (8 Koşu) | 7 Sahne (56 Koşu) |
|---|---|---|---|
| **Keyframe Selection** (DINOv2 TF32 + ORB/RANSAC + Cholesky MAP) | ~5 sn | ~20–30 sn | ~3 dk |
| **COLMAP GPU SIFT + Mapper + Test Registration + Undistort** | ~1–2 dk | ~10–15 dk | ~1.2–1.6 saat |
| **3DGS 30k iter + Render + Metrics (`--data_device cpu`)** | ~3–4.5 dk | ~25–35 dk | ~3–4 saat |
| **Toplam** | **~4–6.5 dk** | **~35–50 dk** | **~4.5–5.5 saat** |
