# AKFS — macOS (Apple Silicon M1 Pro) Yerel Çalıştırma Rehberi

Bu rehber, **Keyframe-Selector** (AKFS) deney ve değerlendirme hattının tamamını macOS (Apple Silicon) üzerinde yerel olarak çalıştırmak için hazırlanmıştır.

---

## 1. Donanım Profili ve Kritik NVIDIA CUDA Gerçeği

Bu rehber aşağıdaki doğrulanmış yerel makine ortamına göre hazırlanmıştır:

- **İşlemci / GPU:** Apple M1 Pro (`arm64`, Unified Memory: **32 GB**)
- **Boş Disk Alanı:** ~185 GB
- **Python Ortamı:** `uv` + `.venv` (Python `3.14.6`, PyTorch `2.15.0` — `MPS: True`, OpenCV `5.1.0`, NumPy `2.5.5`)
- **Paket Yöneticisi:** Homebrew (`/opt/homebrew/bin/brew`)

### Bileşen Bazlı macOS Uyumluluk Matrisi

| Aşama | Araç / Modül | macOS M1 Pro Desteği | Not |
|---|---|---|---|
| **1. Keyframe Selection** | `experiments/protocol_runner.py`, `run_pipeline.py` | **%100 Native** | `uv run` ile doğrudan çalışır (DINOv2 + ORB/RANSAC + Cholesky MAP). |
| **2. COLMAP SfM + Test Kaydı** | `colmap` (`4.2.1` Homebrew) | **%100 Native (CPU)** | `brew install colmap` ile kurulur; `downstream_colmap_3dgs.py` COLMAP 4.x (`--FeatureExtraction.use_gpu 0` / `--FeatureMatching.use_gpu 0`) ve 3.x bayraklarını otomatik algılar, `QT_QPA_PLATFORM=offscreen` ile çalışır. |
| **3. Resmi Inria 3DGS** | `gaussian-splatting` (`diff-gaussian-rasterization`, `simple-knn`, `fused-ssim`) | **Çalışmaz** | Yalnızca NVIDIA CUDA `.cu` çekirdekleri içerir; Apple Silicon'da derlenemez. |
| **3. Alternatif Mac 3DGS** | **Brush** (WGPU/Metal) veya **OpenSplat** (LibTorch/Metal) | **Native Metal** | Apple Silicon GPU üzerinde doğrudan 3DGS eğitimi yapar. |
| **4. LaTeX Tablo Üretimi** | `experiments/generate_latex_tables.py` | **%100 Native** | SHA-256 doğrulamalı `.tex` tablolarını üretir. |

### İki Uygulanabilir Çalıştırma Stratejisi

- **Strateji A — Tamamen Mac'te (Metal 3DGS: Brush veya OpenSplat):**
  Selection + COLMAP + 3DGS + Metrikler + LaTeX tabloların tamamı tek başına M1 Pro üzerinde koşar; bulut bağımlılığı yoktur.
  > **Bilimsel Protokol Uyarısı:** Aynı deney tablosunda asla Mac Metal 3DGS sonuçları ile Colab/Linux CUDA 3DGS sonuçları karıştırılmamalıdır. Strateji A seçilirse **tüm yöntemler ve tüm sahneler aynı Metal 3DGS motoruyla** koşulmalı; makaledeki *Experimental Setup* bölümünde kullanılan 3DGS motoru (ör. Brush / OpenSplat) ve Apple M1 Pro donanımı açıkça belirtilmelidir.
- **Strateji B — Önerilen Hibrit (Makale Protokolüyle %100 Birebir Uyum):**
  Ağır ön hazırlık olan Selection + COLMAP + `image_registrator` + `image_undistorter` + LaTeX tablo üretimi tamamen Mac'te yapılır (sıfır Colab süresi/maliyeti); yalnızca resmi Inria `gaussian-splatting` (`train.py`, `render.py`, `metrics.py`) adımı Colab L4 veya RunPod RTX 4090 gibi tek bir CUDA GPU'da koşulur.

---

## 2. Adım 1 — Sistem Araçları ve Python Ortamı Kurulumu

### 2.1 Homebrew ile COLMAP ve Derleme Araçlarını Kur

```bash
brew install colmap cmake pkg-config
```

Kurulumu doğrula:

```bash
colmap -h | head -n 5
```

### 2.2 `uv` Ortamını ve Birim Testleri Doğrula

Depo kök dizininde (`/Users/uysalserkan/Documents/GithubRepos/Keyframe-Selector`):

```bash
cd /Users/uysalserkan/Documents/GithubRepos/Keyframe-Selector

# Bağımlılıkların .venv içinde senkron olduğundan emin ol
uv sync

# PyTorch + MPS kontrolü
uv run python -c "import torch, cv2, numpy; print('torch:', torch.__version__, 'mps:', torch.backends.mps.is_available(), 'cv2:', cv2.__version__)"

# Tüm birim testleri çalıştır (29/29 test geçmeli)
uv run python -m unittest tests/test_akfs_spec.py tests/test_protocol_runner.py -v
```

> **DINOv2 MPS Hızlandırma Notu:** `experiments/protocol_runner.py` (satır 275) varsayılan olarak `torch.device("cuda" if torch.cuda.is_available() else "cpu")` seçer; bu nedenle Mac'te DINOv2 çıkarımı CPU üzerinde çalışır. CPU'da da sahne başına yalnızca ~1–2 dakika sürer; istenirse ilgili satır aşağıdaki gibi güncellenerek M1 Pro MPS GPU'su kullanılabilir:
> ```python
> device = torch.device(
>     "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
> )
> ```

---

## 3. Adım 2 — Ham Sahne Verilerinin Hazırlanması (`raws/`)

Yerel `raws/` klasöründeki mevcut durum:
- `raws/family`: **4.393** kare (tam sahne — kullanıma hazır)
- `raws/train`: **301** kare (kısaltılmış/örnek set)

Diğer 6 Tanks & Temples Intermediate sahnesini (`francis`, `horse`, `lighthouse`, `m60`, `panther`, `playground`) Google Drive `selected-frames/raw/` (`1QX6T7lOp8uN7dbis8pxsQ8hYdD6rSiUy`) klasöründen `raws/` altına indir:

```bash
# Önce Drive klasöründeki sahne ID'lerini listele
gdrive readonly ls 1QX6T7lOp8uN7dbis8pxsQ8hYdD6rSiUy

# Örnek: sahneyi raws/<sahne> altına indirmek için (gdrive tree veya klasör indirme ile)
# Tüm 7 sahnenin toplam boyutu ~185 GB boş disk alanına rahatlıkla sığar.
```

> **Fizibilite Notu (`raws/train` için):** `raws/train` yalnızca 301 kare içerdiğinden eğitim havuzu `N_train ≈ 225` olur. `K=200` ve `min_gap=3` koşulu en az `N_train >= 598` kare gerektirdiği için `Train` sahnesinde `fixed_200` beklenen şekilde `infeasible` olarak işaretlenir; `adaptive_matched` ise sorunsuz çalışır. 4.000+ karelik tam sahnelerde `--canonical-max-frames 1000` (`N_train ≈ 750`) parametresini kullan.

---

## 4. Adım 3 — Aşama 1: Keyframe Selection (Tamamen Mac'te)

Önce tek sahneyle hızlı duman testi yap (`Family`, yalnızca `proposed`):

```bash
cd /Users/uysalserkan/Documents/GithubRepos/Keyframe-Selector

uv run python experiments/protocol_runner.py \
  --scene Family \
  --frame-dir raws/family \
  --evidence-root evidence_local \
  --fixed-k 200 \
  --seed 42 \
  --canonical-max-frames 1000 \
  --max-test-frames 40 \
  --methods proposed \
  --skip-existing
```

Ardından mevcut tüm sahneler için 4 temel yöntemi (`uniform`, `kmeans_pca`, `fixed_dpp`, `proposed`) hem `fixed_200` hem `adaptive_matched` bütçelerinde çalıştır (`--skip-existing` sayesinde kesintide kaldığı yerden devam eder):

```bash
cd /Users/uysalserkan/Documents/GithubRepos/Keyframe-Selector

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
    echo "[SKIP] raws/$dir bulunamadı"
    continue
  fi

  echo "=== Selection: $scene ==="
  uv run python experiments/protocol_runner.py \
    --scene "$scene" \
    --frame-dir "raws/$dir" \
    --evidence-root evidence_local \
    --fixed-k 200 \
    --seed 42 \
    --canonical-max-frames 1000 \
    --max-test-frames 40 \
    --methods "uniform,kmeans_pca,fixed_dpp,proposed" \
    --skip-existing
done
```

*(Group 4 ablasyonlarını da eklemek istersen komuta `--include-ablations` bayrağını ekleyebilirsin.)*

Çıktıları kontrol et:

```bash
ls -la evidence_local/evidence-index.json evidence_local/splits/Family/test_filenames.txt
```

---

## 5. Adım 4 — Aşama 2: COLMAP SfM, Ortak Test Kaydı ve Undistortion (Tamamen Mac'te)

macOS'ta `colmap` CUDA desteklemediği için `use_gpu=False` ve `QT_QPA_PLATFORM=offscreen` ile çalıştırılır (`downstream_colmap_3dgs.py`, Homebrew COLMAP 4.2.1 için `--FeatureExtraction.use_gpu 0` / `--FeatureMatching.use_gpu 0` bayraklarını otomatik seçer). Aşağıdaki tek komut, `evidence_local` içindeki her başarılı selection koşusu için:
1. Yalnızca seçilen eğitim kareleri üzerinde standalone COLMAP (`feature_extractor` + `exhaustive_matcher` + `mapper`) kurar,
2. Sahnenin ortak held-out test karelerini (`splits/{Scene}/test_filenames.txt`) dondurulmuş sparse modele `colmap image_registrator` ile kaydeder,
3. `colmap image_undistorter` ile 3DGS'ye hazır `undistorted/` + `test_filenames.txt` klasörünü üretir.

```bash
cd /Users/uysalserkan/Documents/GithubRepos/Keyframe-Selector

QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=8 uv run python - <<'PY'
import json
from pathlib import Path
from experiments.downstream_colmap_3dgs import run_colmap_and_register_test

EVIDENCE_ROOT = Path("evidence_local")
WORK_ROOT = Path("local_work/colmap_runs")
SCENE_DIRS = {
    "Family": Path("raws/family"),
    "Francis": Path("raws/francis"),
    "Horse": Path("raws/horse"),
    "Lighthouse": Path("raws/lighthouse"),
    "M60": Path("raws/m60"),
    "Panther": Path("raws/panther"),
    "Playground": Path("raws/playground"),
}

index_obj = json.loads((EVIDENCE_ROOT / "evidence-index.json").read_text(encoding="utf-8"))
for run_id, meta in sorted(index_obj["runs"].items()):
    man = json.loads((EVIDENCE_ROOT / meta["manifest_path"]).read_text(encoding="utf-8"))
    scene = man["scene"]
    if man["status"] == "infeasible" or scene not in SCENE_DIRS or not SCENE_DIRS[scene].exists():
        continue

    undist_marker = WORK_ROOT / run_id.replace("/", "__") / "undistorted" / "test_filenames.txt"
    if undist_marker.exists():
        print(f"[SKIP] {run_id} (undistorted hazır)")
        continue

    split_manifest = json.loads((EVIDENCE_ROOT / index_obj["splits"][scene]["path"]).read_text(encoding="utf-8"))
    print(f"[COLMAP] {run_id} (K={man['counts']['selected_frames']})")
    res, log_txt = run_colmap_and_register_test(
        frame_dir=SCENE_DIRS[scene],
        split_manifest=split_manifest,
        selected_source_ids=man["selected_source_frame_ids"],
        work_dir=WORK_ROOT / run_id.replace("/", "__"),
        use_gpu=False,
    )
    log_path = EVIDENCE_ROOT / "logs" / scene / man["method"] / man["budget_label"] / str(man["seed"]) / "colmap.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(log_txt, encoding="utf-8")
    (WORK_ROOT / run_id.replace("/", "__") / "colmap_result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"  -> success={res['success']} reg={res.get('registered_frames')} test_reg={res.get('test_registered_frames')} time={res.get('colmap_wall_time_s')}s")
PY
```

---

## 6. Adım 5 — Aşama 3: 3D Gaussian Splatting Eğitimi ve Değerlendirme

Bu aşamada iki yoldan birini seç:

### Seçenek A1 — Brush (Rust + WGPU / Metal, En Hızlı Kurulum)

[Brush](https://github.com/ArthurBrussee/brush), Apple Silicon Metal üzerinde doğrudan COLMAP `undistorted/` dizinini okuyarak 3DGS eğitimi ve eval görüntüsü üretebilen en hızlı Mac-native araçtır.

```bash
# Rust/Cargo ile kurulum (veya GitHub Releases'tan hazır arm64 binary indir)
brew install rust
cargo install --git https://github.com/ArthurBrussee/brush brush-app --locked

# Örnek tek koşu (30.000 adım, eval görünümü ayrılarak)
brush_cli local_work/colmap_runs/Family__proposed__adaptive_matched__42/undistorted \
  --total-steps 30000 \
  --eval-split-every 8 \
  --export-path local_work/brush_out/Family__proposed__adaptive_matched__42
```

### Seçenek A2 — OpenSplat (C++ / LibTorch + Metal)

[OpenSplat](https://github.com/OpenSplat/OpenSplat), resmi Inria 3DGS flag'lerine en yakın Apple Silicon Metal implementasyonudur.

```bash
# Bağımlılıklar ve Metal ile derleme
brew install cmake opencv libtorch
git clone https://github.com/OpenSplat/OpenSplat.git /tmp/OpenSplat
mkdir -p /tmp/OpenSplat/build && cd /tmp/OpenSplat/build
cmake -DCMAKE_PREFIX_PATH="$(brew --prefix libtorch)" -DOPENSPLAT_BUILD_SIMPLE_TRAINER=ON ..
make -j8

# Örnek tek koşu (30.000 iterasyon)
/tmp/OpenSplat/build/opensplat \
  /Users/uysalserkan/Documents/GithubRepos/Keyframe-Selector/local_work/colmap_runs/Family__proposed__adaptive_matched__42/undistorted \
  -n 30000 \
  -o /Users/uysalserkan/Documents/GithubRepos/Keyframe-Selector/local_work/opensplat_out/Family_proposed.ply
```

> **Ortak Test Seti (`test_filenames.txt`) Notu:** Brush veya OpenSplat ile değerlendirme yaparken mutlaka `undistorted/test_filenames.txt` içindeki **aynı 40 held-out test karesi** üzerinden `PSNR`, `SSIM`, `LPIPS` ve `L1` hesaplanmalıdır. Metrikleri aldıktan sonra `experiments/downstream_colmap_3dgs.py` içindeki `update_run_manifest_and_index()` fonksiyonunu çağırarak `evidence_local/manifests/...` ve `evidence_local/evidence-index.json` dosyalarını SHA-256 doğrulamalı olarak güncelleyebilirsin.

### Seçenek B — Hibrit (Makale İçin Resmi Inria CUDA 3DGS)

Adım 4'te Mac üzerinde ürettiğin `evidence_local/` ve `local_work/colmap_runs/*/undistorted/` klasörlerini yalnızca `train.py --eval --iterations 30000 --data_device cpu`, `render.py --skip_train` ve `metrics.py` aşamaları için bir CUDA GPU'ya (Colab L4 veya RunPod RTX 4090) yükleyip `downstream_colmap_3dgs.py` ile tamamlayabilirsin. Böylece hem makaledeki resmi 3DGS protokolü korunur hem de Selection + COLMAP süresi tamamen Mac'te halledilmiş olur.

---

## 7. Adım 6 — Aşama 4: SHA-256 Doğrulamalı LaTeX Tablolarının Üretilmesi

Tüm koşular `evidence_local/evidence-index.json` içine işlendikten sonra makaledeki 5 LaTeX tablosunu tek komutla üret:

```bash
cd /Users/uysalserkan/Documents/GithubRepos/Keyframe-Selector

uv run python experiments/generate_latex_tables.py \
  --evidence-root evidence_local \
  --output-dir evidence_local/generated_tables
```

Üretilen dosyalar:
- `evidence_local/generated_tables/fixed_budget.tex`
- `evidence_local/generated_tables/adaptive_budget.tex`
- `evidence_local/generated_tables/ablations.tex`
- `evidence_local/generated_tables/efficiency.tex`
- `evidence_local/generated_tables/failures.tex`

---

## 8. Apple M1 Pro (32 GB) Tahmini Süre Tablosu

| İşlem | Tek Koşu (`K=200`) | Tek Sahne (8 Koşu) | 7 Sahne (56 Koşu) |
|---|---|---|---|
| **Keyframe Selection** (DINOv2 + ORB/RANSAC + Cholesky MAP) | ~10–15 sn | ~1–2 dk | ~10–15 dk |
| **COLMAP CPU SfM + Test Registration + Undistort** | ~3–6 dk | ~25–45 dk | ~3–5.5 saat |
| **3DGS Metal (Brush / OpenSplat, 30k iter)** | ~12–28 dk | ~1.5–3.5 saat | ~11–24 saat |
| **LaTeX Tablo Üretimi** | — | — | < 2 sn |

---

## 9. macOS Sorun Giderme (Troubleshooting)

1. **COLMAP headless / Qt pencere hatası:**
   `colmap` çalıştırırken mutlaka `QT_QPA_PLATFORM=offscreen` çevre değişkenini ver; aksi halde `qt.qpa.xcb` veya pencere açma hatası verebilir.
2. **Mac'in uzun koşularda uykuya geçmesi:**
   Gece boyu COLMAP veya Metal 3DGS koşarken komutu `caffeinate` ile sar:
   ```bash
   caffeinate -dimsu bash -c '...komutların...'
   ```
3. **Klasörlerdeki `.DS_Store` dosyaları:**
   `Keyframe-Selector` yalnızca görüntü uzantılarını (`.jpg`, `.png`, vb.) okur; ancak elle yazdığın scriptlerde klasör dosya sayısı sayarken `.DS_Store`'u hariç tut (`find raws/family -maxdepth 1 -type f -name '*.jpg'`).
4. **Disk alanı yönetimi:**
   7 sahne × 8 koşu `local_work/colmap_runs/*/undistorted` klasörleri biriktikçe ~40–70 GB yer kaplayabilir. İşin biten ve metrikleri `evidence_local/`'e işlenen koşuların `local_work/` alt klasörlerini silebilirsin (`185 GB` boş alan tek seferde de yeterlidir).
5. **CPU çekirdek doygunluğu / ısınma:**
   COLMAP SIFT ve BA adımlarında tüm çekirdekleri kilitlememek için `OMP_NUM_THREADS=8` kullanmak M1 Pro'da hem termal throttling'i azaltır hem arayüzü akıcı tutar.
