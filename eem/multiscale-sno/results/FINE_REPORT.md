# Отчёт: fine-support протокол ранга 192 (MultiscaleSNO с нуля, 3 seed)

**Дата:** 2026-12-16 · **База:** `multiscale-sno`, коммит `d4c26e3` (после `821ffd5`) ·
**Каталог результатов:** `eem/multiscale-sno/results/` · **Артефакты:** только eem/manual, `data/runs/multiscale_sno_fine/`, `experiments/highk_svd_gmsfem` (внешний baseline, не тронут).

## 1. Что сделано

Полностью завершён и задокументирован fine-support протокол ранга 192 на
внешнем датасете `highk_svd_gmsfem` (122 137 узлов, θ=0, k∈[0.05,20],
2000/200/200 train/validation/test). Метки и POD-базис — из `highk_svd_gmsfem`
(CG3-эталон на P1 support-сетке); веса `eem.sno.MultiscaleSNO` обучены **с
нуля** на трёх seed 11/29/47, без low-k prior и без переноса декодера.

- `fine_protocol.py` — обучение и per-seed отчёт (300 эпох, batch 50, Adam
  lr=1e-3, wd=1e-4, cosine, float32, MPS; R=192, J=8, W=8, D=4, sine).
- `fine_multiseed.py` — агрегация трёх seed: mean±SD, медианы, p95, per-seed.
- `fine_diagnostics.py` — по-запросные test-ошибки eem/highk/POD-пол,
  bootstrap 95% CI (10 000 ресемплов на seed), сверка с per-seed отчётами
  до 2e-16 п.п., SHA256 чекпоинтов и исходников в provenance.
- `eem/manual/main.tex` + `figures.py` — раздел `\ref{sec:msno-fine}`,
  таблицы, `fine_protocol.pdf`, `fine_training_efficiency.pdf`,
  `fine_error_profile.pdf`; PDF пересобран (24 стр., 3.7 МБ).
- README `eem/multiscale-sno/README.md` и корневой `README.md` обновлены
  теми же числами.

## 2. Главные числа (test, относительная комплексная FEM L2, %)

| Протокол | [0,2] | [0,6] | [0,20] | overall |
|---|---:|---:|---:|---:|
| eem MultiscaleSNO, веса с нуля (3 seed, 300 эпох) | 2,57±0,39 | 2,15±0,47 | 3,13±0,41 | 3,13±0,41 |
| highk prior+transfer (3 seed, 1000 эпох, N=2000 high-k + 1000 low-k prior) | 1,71±0,14 | 1,16±0,16 | 1,88±0,33 | 1,88±0,33 |
| POD-пол ранга 192 (проекция, per-query среднее по band) | 1,18 | 0,064 | 0,117 | 0,212 |

- Медианы по seed: eem 0,34/0,48/0,58% (low/mid/high); highk 0,23/0,34/0,44%.
- p95: eem 5,72/7,62/14,87%; highk 3,93/2,84/5,88%.
- Отдельные запросы достигают десятков процентов — тяжёлый хвост поднимает
  среднее; медианы на порядок ниже средних.
- Уступка eem-модели highk-модели: 0,86 / 0,99 / 1,25 п.п. по диапазонам.
  **Сравнение не выровнено по бюджету**: highk — 1000 эпох, +20-модный
  low-k prior (22 432 доп. параметра; 1 255 744 против 1 233 312), transfer
  1000 low-k + 2000 high-k запросов. Разницу нельзя целиком относить к prior.

### Bootstrap 95% CI для среднего по тесту (10 000 ресемплов/seed)

| Seed | eem CI | highk CI |
|---|---:|---:|
| 11 | [1,87; 4,20] | [1,21; 2,99] |
| 29 | [2,42; 4,99] | [1,37; 3,07] |
| 47 | [1,77; 4,18] | [0,89; 2,31] |

Интервалы широки — следствие тяжёлого хвоста и 200 test-случаев на seed.

## 3. Проверки целостности

- `fine_diagnostics.json`: schema_version 2, created
  2026-12-16T10:00:40Z, eem_version 1.0.0, numpy 2.5.4, torch 2.15.0.
- provenance SHA256: `fine_diagnostics.py` `30ddfc70d758…`,
  `eem/sno/multiscale.py` `debb9c014569…`.
- checkpoint SHA256: seed_11 `329058a0a595…`, seed_29 `839aa2e06fbc…`,
  seed_47 `b2577b39859f…`.
- reference_checks: 20 сверок пересчитанных средних с per-seed
  `fine_protocol.json`; max |Δ| = 2.2e-16 п.п. (точность до 1e-9, как заявлено).
- Bootstrap CIs сохранены в том же JSON (eem_by_seed / highk_by_seed,
  mean_ci95_pct и median_ci95_pct).

## 4. Что НЕ сделано (границы этапа)

- **Не сгенерирован eem-собственный fine-support датасет.** Метки и POD —
  по-прежнему `highk_svd_gmsfem` (внешний эталон). Это явно зафиксировано в
  методичке и README; протокол назван «fine-support на данных highk», а не
  «end-to-end eem fine-support».
- Не выровнены бюджеты (300 vs 1000 эпох, без prior vs с prior).
- Не добавлены FNO/DeepONet/GMsFEM-baselines на fine-support; нет OOD по
  направлениям/экстраполяции; нет timing-артефакта; нет новой геометрии.

## 5. Решение G0 (из NEXT_PLAN.md) — применимо к текущему состоянию

Текущий результат отвечает на вопрос «можно ли получить разумную точность
на fine-support метках ранга 192» — да, POD-пол 1,18/0,06/0,12% на
[0,2]/[0,6]/[0,20], модель с нуля даёт 2,57/2,15/3,13%. Но **это не eem-метки**:
эталон и базис внешние. Поэтому для статьи нужен следующий этап — генерация
меток средствами `eem` (см. NEXT_PLAN.md, этап 0–2).

Пилот (этап 0) ещё не выполнялся в этой сессии: рабочее дерево уже содержит
готовые highk-артефакты, и полная 2400-полевая генерация не запускалась
(соответствует правилу «одна сессия — один этап»).

## 6. Следующий шаг (предложение)

Этап 0 из `NEXT_PLAN.md` — пилот eem-меток на 12–16 контрольных частотах:
сравнить eem P1 равномерная / P1 градуированная / P2, измерить сеточную
сходимость к CG3-эталону, время на поле, POD-пол ранга 192 train-only, и дать
go/no-go. Запускать только по отдельному подтверждению; не трогать текущие
v1.0 артефакты и подписи.

## 7. Файлы

- `eem/multiscale-sno/fine_protocol.py`, `fine_multiseed.py`,
  `fine_diagnostics.py` — скрипты протокола.
- `eem/multiscale-sno/results/fine_protocol.json/csv`,
  `fine_seeds/seed_{11,29,47}/fine_protocol.json`,
  `fine_multiseed.json`, `fine_diagnostics.json` — численные артефакты.
- `eem/multiscale-sno/results/fine_protocol.pdf`,
  `fine_training_efficiency.pdf`, `fine_error_profile.pdf` — рисунки.
- `eem/manual/main.tex` (раздел `sec:msno-fine`), `main.pdf` (24 стр.).
- `data/runs/multiscale_sno_fine/seed_{11,29,47}/model.pt` — чекпоинты
  (вне Git, SHA256 в provenance).
- `experiments/highk_svd_gmsfem/` — внешний датасет и кэш (не тронут).

## 8. Воспроизведение

```bash
for seed in 11 29 47; do
  python3 eem/multiscale-sno/fine_protocol.py --seed "$seed" \
    --output "eem/multiscale-sno/results/fine_seeds/seed_${seed}"
done
python3 eem/multiscale-sno/fine_multiseed.py
python3 eem/multiscale-sno/fine_diagnostics.py
# рисунки + PDF методички:
python3 eem/manual/figures.py
# (pdflatex/xelatex по eem/manual/main.tex — основной путь make eem-manual)
```

Требуются локальные чекпоинты `data/runs/multiscale_sno_fine/seed_*/model.pt`
и fine-support данные `experiments/highk_svd_gmsfem` (вне Git).