# RTX 5070 Ti — Madde 1 (Timeout Tekrarı) ve Madde 2 (Nitel 3DGS Render Panelleri) Rehberi

Bu rehber, RTX 5070 Ti WSL ortamında (`~/GithubRepos/Keyframe-Selector`) iki opsiyonel ek çalışmayı sıfır veri kaybı ve düşük disk kullanımıyla tamamlamak için hazırlanmıştır:

1. **Madde 1 (~45–75 dk):** `Playground/ablation_q1/adaptive_matched/42` (`3600.2s` timeout) koşusunu `--gs-timeout 7200` ile tamamlayıp tüm `.tex` tablolarını (`generated_tables_v2/`) yenilemek.
2. **Madde 2 (~2.8–3.7 saat):** `Horse` ($K=51$) ve `Lighthouse` ($K=46$) sahnelerinde paylaşılan held-out test görünümlerini yöntemler arası kamera hizalamalı biçimde dışa aktarıp makale için **Figure 3** (`qualitative_renders.pdf`) panelini üretmek.

---

## Adım 0 — Depoyu Güncelle ve Doğrula

```bash
cd ~/GithubRepos/Keyframe-Selector
git pull origin main
uv run pytest tests/test_akfs_spec.py tests/test_protocol_runner.py -v
```

> Beklenen çıktı: Tüm testlerin hatasız geçmesi. GPU ve 3DGS eklenti kontrolü gerekirse `docs/RTX5070TI_LOCAL_SETUP.md` Adım 3.2'ye bakın.

---

## Adım 1 — Madde 1: Tek Timeout Koşusunu Tamamla (~45–75 dk)

Mevcut `evidence_v2/` içindeki diğer 159 koşuya dokunmadan yalnızca başarısız olmuş `Playground/ablation_q1/adaptive_matched/42` koşusunu 7200 saniye zaman aşımıyla yeniden çalıştırır ve tüm 5 LaTeX tablosunu günceller:

```bash
cd ~/GithubRepos/Keyframe-Selector

uv run python experiments/downstream_colmap_3dgs.py \
  --evidence-root evidence_v2 \
  --frame-dir raws/playground \
  --scene Playground \
  --gs-repo ../gaussian-splatting \
  --work-root local_work/runs_retry \
  --iterations 30000 \
  --data-device auto \
  --gs-timeout 7200 \
  --retry-failed \
  --only-runs Playground/ablation_q1/adaptive_matched/42

uv run python experiments/generate_latex_tables.py \
  --evidence-root evidence_v2 \
  --output-dir generated_tables_v2
```

Doğrulama (`failures.tex` içinde yalnızca `Train` `infeasible` satırları kalmalı; `3dgs_train_failed` kalkmalı):

```bash
cat generated_tables_v2/failures.tex
```

---

## Adım 2 — Madde 2: Nitel 3DGS Test Renderlarını Dışa Aktar (~2.8–3.7 saat)

`--skip-manifest-update` bayrağı sayesinde `evidence_v2/` manifest ve metrikleri değiştirilmez; yalnızca her koşu bittikten hemen sonra `renders/`, `gt/`, `results.json`, `per_view.json` ve hizalı `view_index.json` dosyaları `qualitative_renders/` klasörüne kopyalanır ve ağır ara çalışma klasörü (`local_work/runs_qual`) otomatik silinir.

**Standart 4 yöntem (`Uniform`, `Fixed DPP`, `ORB/RANSAC`, `Proposed (AKFS)`) — 8 koşu (~2.8–3.7 saat):**

```bash
cd ~/GithubRepos/Keyframe-Selector

for pair in "Horse:horse" "Lighthouse:lighthouse"; do
  scene="${pair%%:*}"
  dir="${pair##*:}"
  runs="${scene}/uniform/adaptive_matched/42,${scene}/fixed_dpp/adaptive_matched/42,${scene}/geometry_baseline/adaptive_matched/42,${scene}/proposed/adaptive_matched/42"

  echo "================ QUALITATIVE: $scene ================"
  uv run python experiments/downstream_colmap_3dgs.py \
    --evidence-root evidence_v2 \
    --frame-dir "raws/$dir" \
    --scene "$scene" \
    --gs-repo ../gaussian-splatting \
    --work-root local_work/runs_qual \
    --iterations 30000 \
    --data-device auto \
    --gs-timeout 7200 \
    --no-skip-completed \
    --skip-manifest-update \
    --export-renders-dir qualitative_renders \
    --only-runs "$runs"
done
```

> **Daha hızlı seçenek (~2.0–2.6 saat):** `Fixed DPP` sütununu atlayıp sadece 3 yöntem (`uniform`, `geometry_baseline`, `proposed`) için koşmak istersen yukarıdaki `runs=` satırından `${scene}/fixed_dpp/adaptive_matched/42,` parçasını çıkarıp Adım 3'te `--methods uniform,geometry_baseline,proposed` verebilirsin.

---

## Adım 3 — Figure 3 Nitel Karşılaştırma Panelini Oluştur (~5 sn)

```bash
cd ~/GithubRepos/Keyframe-Selector

uv run python experiments/build_qualitative_panel.py \
  --renders-root qualitative_renders \
  --scenes Horse,Lighthouse \
  --methods uniform,fixed_dpp,geometry_baseline,proposed \
  --budget adaptive_matched \
  --seed 42 \
  --budget-map "Horse=K=51,Lighthouse=K=46" \
  --output-pdf qualitative_renders/qualitative_renders.pdf \
  --output-preview qualitative_renders/qualitative_renders_preview.png \
  --output-provenance qualitative_renders/qualitative_provenance.json
```

Script, her sahne için tüm yöntemlerde ortak kaydedilmiş test kameralarının en yüksek PSNR kontrastlı ilk 5 adayını (`source_filename`) terminale yazdırır ve seçimi otomatik yapar. `qualitative_renders/qualitative_renders_preview.png` dosyasını inceleyip listedeki başka bir ortak kareyi seçmek istersen `--views` ile anında yeniden üretebilirsin:

```bash
uv run python experiments/build_qualitative_panel.py \
  --renders-root qualitative_renders \
  --scenes Horse,Lighthouse \
  --methods uniform,fixed_dpp,geometry_baseline,proposed \
  --budget adaptive_matched \
  --seed 42 \
  --budget-map "Horse=K=51,Lighthouse=K=46" \
  --views "Horse=frame_0120.jpg,Lighthouse=frame_0344.jpg" \
  --output-pdf qualitative_renders/qualitative_renders.pdf \
  --output-preview qualitative_renders/qualitative_renders_preview.png \
  --output-provenance qualitative_renders/qualitative_provenance.json
```

---

## Adım 4 — Makaleye Entegrasyon İçin Geri Gönderilecek Hafif Dosyalar

Çalışma tamamlandığında yalnızca şu hafif dosyaları Mac ortamına / sohbete paylaşman yeterlidir (ham render klasörlerinin tamamını kopyalamana gerek yok):

1. `generated_tables_v2/ablations.tex`
2. `generated_tables_v2/adaptive_budget.tex`
3. `generated_tables_v2/efficiency.tex`
4. `generated_tables_v2/failures.tex`
5. `generated_tables_v2/fixed_budget.tex`
6. `qualitative_renders/qualitative_renders.pdf`
7. `qualitative_renders/qualitative_renders_preview.png`
8. `qualitative_renders/qualitative_provenance.json`
