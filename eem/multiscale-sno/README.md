# eem.multiscale-sno — многомасштабный спектральный SNO

Проект реализует многомасштабный нейрооператор над коэффициентами
комплексного POD и встраивает его в `eem.models.PODOperator`. Архитектура
воспроизводит оператор из серии
[`multiscale_sample_study`](../../experiments/multiscale_sample_study/results/REPORT.md):
`J` независимых ветвей с обучаемыми масштабами входа, общий POD-декодер и
физическая FEM-метрика на выходе. Новый код живёт в пакете (`eem/sno/multiscale.py`,
`eem/models/emd.py`), а этот каталог — проект и руководство к нему.

## Что именно считается

Сеть получает признаки запроса
`z = [(k − μ_k)/σ_k, cos θ, sin θ, m_1, …]` и предсказывает нормированные
коэффициенты комплексного POD:

```
â = Σ_{j=1}^{J} γ_j F_j(s_j z)
```

Ветвь `F_j` — линейный подъём `z → R×W`, нелинейность, `D` остаточных
блоков и голова `W → 2` (Re и Im). Блок имеет вид

```
Z ← Z + D^{-1/2} σ(Z W_loc + b + B Z W_ch)
```

`B` смешивает строки-POD-моды, `W_loc` и `W_ch` — скрытые каналы. Масштабы
`s_j` и веса `γ_j` обучаются вместе с сетью; `γ` не нормируется на единицу.
Вещественный масштаб выхода `s = sqrt(mean_train |c|²)` строится только по
train; потеря равна той же относительной FEM-метрике, что и у обычного SNO:

```
ℓ_i² = (s²‖â_i − c_i/s‖² + ‖r_i‖²_M) / ‖u_i‖²_M .
```

При `d=3`, `R=20`, `W=8`, `D=4`, `J=8` число обучаемых параметров равно
`22 432` — ровно как в сохранённой серии. Одноветвевой вариант того же
бюджета (`J=1`, `W=46`, GELU) имеет `22 488` параметров.

Проверка совместимости: `MultiscaleSNO` строго загружает `state_dict`
исторического checkpoint'а
`experiments/multiscale_sample_study/runs/n1000/mscale_sno/seed_11/model.pt`
и воспроизводит его test-предсказания с максимальным относительным
расхождением около `2·10⁻⁶` (тест пропускается, если локальных артефактов
эксперимента нет).

## Активации: GELU против sine

В исходной серии использовалась `sine`. На датасете `data/scattering_100x8`
мы сравнили обе активации при одинаковом бюджете: `R=20, W=8, D=4, J=8`,
150 эпох, batch 50, Adam `lr=1e-3`, weight decay `1e-4`, два seed.
Тестовая средняя относительная L2-ошибка:

| Активация | seed 11 | seed 29 |
| --- | ---: | ---: |
| `sine` | 26,85% | 16,52% |
| `gelu` | **6,66%** | **6,73%** |

Обе модели имеют 22 432 параметра; различие — только активация. `sine`
сильнее подгоняет train (2,7–3,4%) и хуже переносит на validation/test,
GELU обобщает заметно лучше. Поэтому по умолчанию в `eem` выбрана `gelu`;
`--activation sine` остаётся для воспроизведения исходной серии.

**Ограничение.** На том же `scattering_100x8` при 150 эпохах одноветвевой
коэффициентный SNO (`J=1, W=46, GELU`, 22 488 параметров) даёт test mean
1,56%, то есть выигрыш исходной многомасштабной серии не переносится на эту
физику и объём выборки автоматически. Многомасштабная модель остаётся
инструментом для экспериментов с большими выборками; её следует сравнивать
с одноветвевым вариантом на конкретной задаче.

## Мелкая сетка и ранг 192

Чисто eem-поля на равномерной reference-сетке (h≈0.02, 53 246 узлов)
с 300 частотами × 8 направлений и 201 train-частотой всё ещё дают
тестовый POD-пол 22,6% при ранге 256 на [0,20] — этого недостаточно.
Для исправления использован уже проверенный fine-support датасет
`highk_svd_gmsfem`: та же геометрия и материал, 122 137 узлов,
2000/200/200 train/validation/test-полей, θ=0, k∈[0.05,20],
train-only POD ранга 192 (CG3-эталон на P1 support-сетке). Модель
`eem.sno.MultiscaleSNO` (R=192, J=8, W=8, D=4, sine) обучена **с нуля**
300 эпох, batch 50, Adam `lr=1e-3`, `wd=1e-4` на seed 11/29/47; без low-k
prior и без переноса декодера. Метки и POD-базис — из `highk_svd_gmsfem`,
веса eem-модели обучены на них с нуля. Ошибки ниже — среднее ± SD по трём
seed для test-запросов поддиапазонов (20/60/200 случаев на seed), проценты:

| Модель / протокол | `[0,2]` | `[0,6]` | `[0,20]` |
| --- | ---: | ---: | ---: |
| eem MultiscaleSNO, веса с нуля (3 seed) | 2,57 ± 0,39 | 2,15 ± 0,47 | 3,13 ± 0,41 |
| highk_svd_gmsfem best, N=2000 (prior+transfer, 3 seed) | 1,71 ± 0,14 | 1,16 ± 0,16 | 1,88 ± 0,33 |
| POD-пол ранга 192, test | 1,18 | 0,43 | 0,21 |

Это снижает ограничение исходных 55,68/89,08/97,47%: POD-пол ранга 192
равен 1,18/0,43/0,21%, но в `[0,2]` он остаётся заметным — 1,18% против
2,57% у eem-модели. По средним eem-модель с нуля уступает highk-модели с
prior и transfer на 0,86/0,99/1,25 п.п. Медианы по диапазонам (средние по
seed'ам) — 0,34/0,48/0,58%, p95 — 5,72/7,62/14,87%: средние поднимают
редкие трудные частоты. Числа highk-строки посчитаны по
сохранённому [`per_k.csv`](../../experiments/highk_svd_gmsfem/results/per_k.csv)
(N=2000, три seed); это близкая, но не та же модель: к R=192-части добавлен
20-модный low-k prior (22 432 параметра; 1 255 744 против 1 233 312),
transfer с 1000 low-k + 2000 high-k запросами и 1000 эпох против 300 у
eem-модели.

Fine-support датасет и кэш лежат в `experiments/highk_svd_gmsfem` и не
входят в Git (генерируются командами highk-эксперимента). Воспроизведение:

```bash
for seed in 11 29 47; do
  python3 eem/multiscale-sno/fine_protocol.py --seed "$seed" \
    --output "eem/multiscale-sno/results/fine_seeds/seed_${seed}"
done
python3 eem/multiscale-sno/fine_multiseed.py
python3 eem/multiscale-sno/fine_diagnostics.py
```

Per-seed отчёты — в [`results/fine_seeds/`](results/fine_seeds/);
агрегаты трёх seed — [`results/fine_multiseed.json`](results/fine_multiseed.json).
По-запросные ошибки test-полей (eem-модель, highk N=2000 по трём seed и
POD-пол) — в [`results/fine_diagnostics.json`](results/fine_diagnostics.json);
скрипт сверяет пересчитанные средние с per-seed `fine_protocol.json` и
сохраняет bootstrap-интервалы. По ним в методичке строятся графики
обучения/data efficiency и профиля ошибки по `k`. Скрипт требует локальные
checkpoint'ы `data/runs/multiscale_sno_fine/seed_{11,29,47}/model.pt` и
fine-support данные highk.

## Грубосеточная диагностика: диапазоны `k` (h=0.04, rank 20/24)

Скрипт [`bands.py`](bands.py) создаёт/проверяет три независимых eem-датасета
по 100 частот × 8 направлений при `h=0.04` и одинаковом материале; split
536/136/128, меняется только диапазон. Для каждого диапазона с нуля
обучаются `MultiscaleSNO` (R=20, J=8, W=8, GELU, 150 эпох, batch 50,
`lr=1e-3`, `wd=1e-4`), одноветвевой коэффициентный SNO (R=20, W=46,
22 488 параметров) и штатный eem SNO (Chebyshev, R=24, W=64, 150 эпох,
batch 32, `lr=5e-3`, `wd=1e-5`, 410 766 параметров). Seed 11 и 29; случаи k=0 исключены из
средних (в validation они дают точно ноль), checkpoint выбирается по
validation. Во всех трёх датасетах по 100 частот, поэтому шаг по `k` разный
(0,02 / 0,06 / 0,20): это сравнение при одинаковом числе train-полей, а не
только при одинаковой длине волны. Значения ниже — средняя индивидуальная тестовая относительная
L2-ошибка, %, среднее ± SD по двум seed:

| Диапазон `k` | MultiscaleSNO | 1 ветвь (W=46) | eem SNO | POD-пол r=20 / r=24 |
| --- | ---: | ---: | ---: | ---: |
| `[0, 2]` | 55,68 ± 0,69 | 33,27 ± 4,86 | **2,56 ± 0,59** | 0,23 / 0,11 |
| `[0, 6]` | 89,08 ± 0,99 | 91,45 ± 2,55 | **39,96 ± 0,22** | 37,26 / 32,06 |
| `[0, 20]` | 97,47 ± 0,09 | 99,24 ± 0,01 | **90,85 ± 0,86** | 82,88 / 81,07 |

POD-пол — ошибка проекции на train-POD-базу соответствующего ранга; он
ограничивает любую модель с фиксированным рангом. Отсюда главное:
на `[0, 6]` и `[0, 20]` текущий eem-протокол с рангом 20/24 и сеткой
`h=0.04` упирается в представление, а не в качество оптимизации; для
качественного средне- и высокочастотного сравнения нужны подбор ранга
и/или более мелкая сетка. На `[0, 2]` POD-пол мал, но `MultiscaleSNO` всё
равно существенно уступает штатному eem SNO и одноветвевой модели.
Дополнительная проверка seed 11 на `[0, 2]` с 1000 эпохами снижает ошибку
MultiscaleSNO до 35,20%, но разрыв с eem SNO сохраняется.

Исправление этого ограничения на мелкой сетке и ранге 192 приведено выше.

Воспроизведение:

```bash
python3 eem/multiscale-sno/bands.py
```

Скрипт пишет [`results/bands.json`](results/bands.json),
[`results/bands.csv`](results/bands.csv) и обученные операторы
в `data/runs/multiscale_sno_bands/`. Полные истории обучения и
по-сидовые метрики лежат в JSON.

## Запуск

Из корня репозитория:

```bash
# CLI пакета; по умолчанию активация GELU
python3 -m eem.models train --dataset data/scattering_100x8 \
  --output data/runs/multiscale_sno --architecture multiscale \
  --rank 20 --width 8 --depth 4 --branches 8 --activation gelu \
  --epochs 150 --batch-size 50 --learning-rate 1e-3 --weight-decay 1e-4

# тот же запуск через проект и с записью metrics.json
python3 eem/multiscale-sno/run.py --dataset data/scattering_100x8 \
  --output data/runs/multiscale_sno --epochs 150

# быстрый smoke-test на маленьком датасете
python3 eem/multiscale-sno/run.py --quick --output /tmp/multiscale_sno_quick
```

Датасет `data/scattering_100x8` создаётся командами `make eem-data` или
`make eem-multiscale` (Docker); в уже подготовленном рабочем каталоге он
лежит в `data/`. Другой датасет `eem` подключается через `--dataset`.

Ноутбук: [`multiscale_sno.ipynb`](multiscale_sno.ipynb). Он проходит путь
от POD-базы до обучения и инференса, сравнивает `gelu`/`sine` и одноветвевой
вариант того же бюджета, строит кривые train/validation, вклад ветвей по `k`
и профили ошибки по `k`/`θ`, а в конце показывает таблицу и график трёх
диапазонов, включая fine-support результат ранга 192. Запуск без браузера:

```bash
docker compose exec -T dolfinx-complex python3 -m nbconvert --to notebook --execute \
  --output-dir tmp/eem-notebooks eem/multiscale-sno/multiscale_sno.ipynb
```

## API

```python
import eem
from eem.models import OperatorConfig, PODOperator

dataset = eem.datasets.load_dataset("data/scattering_100x8")
config = OperatorConfig(
    architecture="multiscale", rank=20, width=8, depth=4, branches=8,
    activation="gelu", epochs=150, batch_size=50,
    learning_rate=1e-3, weight_decay=1e-4, seed=11, device="cpu")
operator = PODOperator.fit(dataset, config)
print(operator.evaluate(dataset, "test")["mean"])
print(operator.describe()["branch_diagnostics"])
operator.save("data/runs/multiscale_sno")

restored = PODOperator.load("data/runs/multiscale_sno")
field = restored(1.5, 0.7)          # поле u_s на узлах сетки
```

Архитектура выбирается полем `OperatorConfig.architecture`; при
`architecture="sno"` сохраняется прежний `Encoder → SNO → Decoder`. Модель
использует тот же `PODBasis`/`SVDBasis`, тот же `mass_norm2`-loss и то же
сохранение, что и остальные операторы `eem`.

## Проверка

```bash
.venv/bin/python -m pytest eem/tests/test_multiscale.py -q   # 14 тестов
.venv/bin/python -m pytest eem/tests -q                       # 68 тестов всего
```

Покрыты формы и число параметров (включая 22 432), веса ветвей, обе
активации, валидация конфигурации, масштаб выхода, совпадение train-loss с
FEM-метрикой, обучение, сохранение/загрузка и совместимость с историческим
checkpoint'ом, служебные функции трёхдиапазонного отчёта и наличие
fine-результатов, multi-seed агрегатов и per-case диагностик. Полный набор `eem` включает 31 тест, требующий complex
DOLFINx, и пропускает их вне контейнера.

## Файлы

| Путь | Назначение |
| --- | --- |
| [`../sno/multiscale.py`](../sno/multiscale.py) | `MultiscaleSNO`, `ScaledBranch`, `MultiscaleBlock` |
| [`../models/emd.py`](../models/emd.py) | выбор архитектуры, масштаб выхода, обучение и хранение |
| [`../tests/test_multiscale.py`](../tests/test_multiscale.py) | архитектурные и сквозные проверки |
| [`run.py`](run.py) | тонкий CLI обучения/оценки поверх `eem` |
| [`bands.py`](bands.py) | три диапазона `k`: подготовка данных, обучение и отчёт |
| [`results/bands.json`](results/bands.json), [`results/bands.csv`](results/bands.csv) | численные результаты и истории |
| [`fine_protocol.py`](fine_protocol.py) | fine-support rank 192: переобучение и отчёт |
| [`results/fine_protocol.json`](results/fine_protocol.json), [`results/fine_protocol.csv`](results/fine_protocol.csv) | fine-результаты и история |
| [`fine_diagnostics.py`](fine_diagnostics.py) | fine-support: по-запросные test-ошибки для графиков |
| [`results/fine_diagnostics.json`](results/fine_diagnostics.json) | eem/highk/POD per-case ошибки и сводка |
| [`fine_multiseed.py`](fine_multiseed.py) | агрегация трёх seed'ов fine-support |
| [`results/fine_multiseed.json`](results/fine_multiseed.json) | mean/SD по seed'ам и per-seed отчёты |
| [`multiscale_sno.ipynb`](multiscale_sno.ipynb) | рабочее демо |
| [`../manual/main.pdf`](../manual/main.pdf) | методичка, раздел «Многомасштабный SNO» |
