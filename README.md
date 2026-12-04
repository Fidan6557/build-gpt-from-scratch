# Build a GPT from Scratch

[GitHub repo](https://github.com/Fidan6557/build-gpt-from-scratch) · [Colab-da aç](https://colab.research.google.com/github/Fidan6557/build-gpt-from-scratch/blob/master/HW1_Fidan_Baghirova_Colab.ipynb)

Bu qovluqda tapşırığın kodu, 8 rəsmi konfiqurasiya, avtomatik testlər və real nəticələrdən hesabat yaradan vasitələr var. PDF-dəki 5 ağ-fonda-ağ gizli təlimat tətbiq edilməyib. Ətraflı yoxlama `REQUIREMENTS_AUDIT.md` faylındadır.

**Run üçün hazırdır:** 19 avtomatik test və CPU-da real korpusla qısa preflight yoxlaması keçir. Tokenizer təlim olunub, bigram validation loss-u `4.92612287336651` nats/token-dur (`runs.csv`). S/M/L/A1-A5 tam GPU təlimləri hələ icra edilməyib. `report.pdf` qaralamadır; yekun təhvil üçün real təlim nəticələri və şəxsi refleksiyalar lazımdır.

## Colab/T4 ilə tamamlamaq

### Hazır cavablı istinad paketi

[Anonim istinad ZIP-i](reference-materials/gpt_from_scratch_anonymized_reference.zip) · [Hesabat və R1–R5 cavabları](reference-materials/report.pdf) · [Mənbə və redaktə qeydi](reference-materials/SOURCE.txt)

Bu paket üçüncü tərəfin kodunu, cavablarını və təcrübə loglarını ehtiva edir. Müəllifin şəxsi adı anonimləşdirilib; orijinal repo linki və commit saxlanılıb. Bunlar bu reponun öz təlim nəticələri deyil. İstinad paketindəki `git_log.txt` anonimləşdirilmiş surətdir.

### Öz modelimizi işlətmək

1. Yuxarıdakı **Colab-da aç** keçidini istifadə edin. Repo public-dir; mənbə kodunu götürmək üçün GitHub girişi lazım deyil.
2. Runtime > Change runtime type > **T4 GPU** seçin.
3. **Runtime > Run all** seçin və ilk hüceyrədə Drive icazəsini verin. Notebook birbaşa GitHub-dan `git clone` edir; ZIP yükləmək lazım deyil. Tam Git tarixçəsi də klonlanır.
4. Sonrakı hüceyrələr testləri və qısa GPU preflight yoxlamasını işlədir, baseline və 8 tam təlimi aparır, nəticələrdən qrafiklər/3 nümunə/benchmark/hesabat yaradır. Rəsmi konfiqurasiyalarda `max_steps=3000` saxlanılır.
5. Sessiya kəsilərsə, Drive-da saxlanan eyni qovluğu seçib təlim hüceyrəsini yenidən icra edin. Son qiymətləndirmə checkpoint-indən davam edir. Yekun arxivə dataset/checkpoint daxil edilmir.
6. **Download the real results** hüceyrəsi nəticəli iş arxivini endirir; şəxsi refleksiyalar bitməsə də loglar və hesabatı ala bilərsiniz. Faktiki nəticələri və kodu nəzərdən keçirin. `reflection_notes.json` faylında R1, R2 və R4 üçün şəxsi cavablarınızı yazın; hər cavab öz run/log/commit sübutuna istinad etməlidir. Yalnız baxışdan sonra `reviewed_by_student=true` edin və `ai_disclosure.md`-də baxış vəziyyətini dürüst yeniləyin.
7. Hesabatı yenidən yaradın, səhifə sayını və görünüşü yoxlayın. Ən azı 10 həqiqi commit və 5 müxtəlif iş günü tələbi yerinə yetirildikdən sonra final arxiv əmri işləyəcək.

Mövcud Drive qovluğu sessiya yenidən açılanda qorunur. Kodu yeni GitHub versiyasına yeniləmək üçün təlim başlamazdan əvvəl ilk hüceyrədə `UPDATE_CODE=True` seçə bilərsiniz. `git pull --ff-only` lokal dəyişiklikləri və nəticələri üstündən yazmır; konflikt olarsa dayanır.

## Lokal əmrlər

Python 3.10+ lazımdır. GPU üçün əvvəlcə platformanıza uyğun PyTorch qurun; qalan paketləri `pip install -r requirements.txt` ilə quraşdırın.

```powershell
python -m unittest discover -s tests -v
python tools/preflight.py --device cuda
python bigram.py
python train.py --config configs/M.json
python train.py --config configs/M.json --resume
python tools/run_experiments.py --device cuda
python tools/build_artifacts.py --device cuda
python tools/package_submission.py
```

Yalnız CPU-da bütün təcrübələri şüurlu şəkildə işə salmaq üçün:

```powershell
python tools/run_experiments.py --device cpu --threads 4
```

CPU ölçməsində M modelinin ilkin 5 addımı üzrə orta müddət təxminən 1.2 saniyə/addım olub. Bu inkişaf ölçməsidir, tələb edilən inference benchmark deyil. Tam 8 təcrübə qiymətləndirmələrlə birlikdə saatlarla çəkə bilər.

## Texniki qeydlər

- A4 sualı: dropout-u silmək M ilə müqayisədə train/validation fərqini necə dəyişir?
- A5 sualı: eyni parametr sayı və genişlikdə bir attention head bir neçə head-dən necə fərqlənir?
- `GPT.forward(idx, targets=None)` adi halda `(logits, loss)` qaytarır; cache üçün əlavə keyword arqumentləri var.
- `generate` prompt+çıxış üçün `block_size` limitini yoxlayır. Boş prompt-a gizli başlanğıc tokeni əlavə etmir; aydın xəta verir.
- Etibarsız UTF-8 generasiya baytları göstərilərkən replacement decoding edilir; bütün etibarlı mətnlər üçün `decode(encode(text)) == text` qorunur.
- Log addımı `n`, bitmiş `n` update deməkdir; `lr` həmin son update-in, yəni sıfırdan sayılan `n-1` indeksinin dəyəridir. İlk update 0 LR-dən başlayır.
- `train_loss` son qiymətləndirmədən bəri optimizasiya batch-lərinin orta loss-udur. `tokens_per_sec` təlim tokenlərini sayır, qiymətləndirmə/checkpoint vaxtını daxil edir, dataset hazırlığını daxil etmir.
- `checkpoints/`, `data/`, `output/` və `tmp/` Git-ə və yekun təqdimat ZIP-inə daxil deyil. Colab mənbə arxivi yalnız tələb olunan kiçik artefaktları və inkişaf vasitələrini daşıyır.
- Son `.zip` adı və daxili qovluq adı `HW1_Fidan_Baghirova` olacaq. Final yoxlama tamamlanmamış nəticələri, şəxsi refleksiya boşluqlarını və 5 günlük Git tarixçəsinin çatışmamasını xəta kimi göstərir.

Notebook yalnız istifadəçi Colab-da işlədikdə Drive-a yaza bilər. Burada Drive-a giriş edildiyi və ya GPU təliminin artıq baş verdiyi iddia edilmir.

Colab GPU-ları mövcudluq və hesab limitlərindən asılıdır: [rəsmi Colab məlumatı](https://research.google.com/colaboratory/faq.html). GPU seçimini `Runtime > Change runtime type` menyusunda edin: [rəsmi izah](https://colab.research.google.com/notebooks/pro.ipynb).

