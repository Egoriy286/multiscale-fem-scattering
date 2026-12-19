# eem: многомасштабное моделирование МКЭ

Пакет для двумерной задачи рассеяния: комплексный P1 МКЭ на мелкой сетке,
GMsFEM-редукция на крупную сетку и генерация датасетов в каталог `data/`.
Коэффициенты `A = alpha I`, `n`; неизвестная — рассеянное поле `u_s`,
`u_tot = u_i + u_s`, `u_i = exp(i k d·x)`:

```
a(u_s, v) = F(v),
a(u, v) = ∫ alpha ∇u·∇v̄ dx - k² ∫ n u v̄ dx - i k ∮_∂Ω u v̄ ds,
F(v)   = ∫ (1 - alpha) ∇u_i·∇v̄ dx + k² ∫ (n - 1) u_i v̄ dx.
```

Полное изложение — методичка [`manual/main.pdf`](manual/main.pdf), версия 1.0
(исходник [`manual/main.tex`](manual/main.tex), сборка `make eem-manual`):
постановка, МКЭ, GMsFEM, POD в массе, SNO, архитектура, численные результаты,
диагностические графики и расширенная библиография.
Нумерация тегов материалов и CAD совпадают с `gmsfem`, поэтому числа
сравнимы с сохранёнными экспериментами проекта.

## Состав

| Модуль | Содержимое |
| --- | --- |
| [`fem/readers.py`](fem/readers.py) | чтение `.msh`: **gmsh** с physical surfaces/curves (по умолчанию) и DOLFINx; согласование узлов; генерация и кэш сеток |
| [`fem/model.py`](fem/model.py) | сетка `FineMesh`, материалы `MaterialField`, элементные матрицы, правая часть, `FineScaleProblem` |
| [`fem/solver.py`](fem/solver.py) | `HelmholtzSolver` (LU-кэш по паре материал/частота), локальные задачи, L2-нормы |
| [`fem/multiscale.py`](fem/multiscale.py) | устарел — заменён пакетом [`gmsfem/`](gmsfem/__init__.py), сохранён для совместимости |
| [`gmsfem/`](gmsfem/__init__.py) | GMsFEM поверх `eem.fem`: функции разбиения `χ`, спектральный базис Type 1/2, пролонгация `P`, Галёркин |
| [`datasets/`](datasets) | рецепт, планирование, генерация, загрузка и инспекция датасетов |
| [`pod/`](pod) | базисы в согласованной массе `M`: `PODBasis` (комплексный) и `SVDBasis` (`Re`/`Im` раздельно) |
| [`sno/`](sno) | спектральные слои (Чебышёв/Фурье), `SpectralNeuralOperator` и многомасштабный `MultiscaleSNO` |
| [`models/`](models) | `Encoder → SNO → Decoder` или `MultiscaleSNO`, обучение, оценка, сохранение; CLI `python3 -m eem.models` |
| [`utils/core.py`](utils/core.py) | самописные утилиты: атомарный ввод-вывод, split по группам, seed, окружение |
| [`utils/metrics.py`](utils/metrics.py) | единственная метрика пакета — относительная комплексная P1 L2 |

**GMsFEM вместо `fem/multiscale.py`.** Многомасштабная редукция вынесена в
пакет [`eem/gmsfem/`](gmsfem/__init__.py) с тем же API (`build_coarse_space`,
`MultiscaleSolver`, `solve_reduced` и др.); `fem/multiscale.py` оставлен
только для совместимости и более не развивается. Два физических предостережения:
при `k = 0` падающая плоская волна сводится к константе, и поле рассеяния
тождественно равно нулю — рассеивать нечего, нулевая частота оператору ничего
не даёт. При больших `k` (верхняя граница `k_range` до 20) решение быстро
осциллирует: сеточная погрешность растёт, и фиксированная сетка `h` перестаёт
гарантировать сходимость — для высоких частот `h` нужно уменьшать вместе с `k`
(универсальной сеточной оценки здесь нет).
| [`viz.py`](viz.py) | рисунки: материалы, поля, ошибки, крупный базис, спектр, сходимость |
| [`verify.py`](verify.py) | независимые проверки: DOLFINx/PETSc-решение, невязки, эталоны, аудит меток |
| [`architecture.md`](architecture.md) | карта кода и контракты (полные формулы — в методичке) |
| [`manual/`](manual) | методичка: `main.tex` → `main.pdf`, `figures.py` (графики, `summary.json`) |
| [`notebooks/`](notebooks) | `fem_check.ipynb`, `dataset_check.ipynb`, `sno_check.ipynb`, `inference.ipynb` |
| [`multiscale-sno/`](multiscale-sno/README.md) | проект Multiscale SNO: руководство, `run.py`, ноутбук |

Тяжёлые зависимости (`dolfinx`, `gmsh`, `petsc4py`, `torch`) подключаются
лениво: `import eem` не тянет ни FEM, ни PyTorch, а подмодули доступны как
`eem.fem`, `eem.pod`, `eem.sno`, `eem.models`, `eem.datasets`, `eem.utils`,
`eem.viz`, `eem.verify`.

## Сетка: gmsh и physical surfaces

`load_mesh(path, backend="auto" | "gmsh" | "dolfinx")`:

* `"gmsh"` — чистый `gmsh`: material tag берётся из **physical surfaces**
  (dim 2), внешняя граница — из **physical curves** (dim 1, теги 11..14).
  DOLFINx, MPI и complex PETSc не нужны. Треугольник без physical surface —
  ошибка, а не тихий пропуск.
* `"dolfinx"` — `dolfinx.io.gmsh`; нумерация DOF как в сохранённых артефактах.
* `"auto"` — DOLFINx, если он доступен, иначе gmsh.

```python
mesh = eem.fem.load_mesh("data/scattering_k0_20/etal.msh", backend="gmsh")
print(mesh.readout.physical_surfaces, mesh.readout.physical_curves)
```

Порядок узлов у читателей разный, поэтому сверки (сборка против DOLFINx,
эталонные поля, аудит меток) переставляют массивы по координатам
(`fem.readers.match_nodes`), а не полагаются на совпадение нумерации.

## Быстрый старт

Всё выполняется в контейнере `dolfinx-complex` (из корня репозитория):

```bash
make docker-up

docker compose exec -T dolfinx-complex python3 -c "
from eem.fem import HelmholtzSolver, MultiscaleSolver, material_from_case
fine = HelmholtzSolver.from_mesh_file('gmsfem/meshes/fine_n20_h0p04.msh')
material = material_from_case(fine.mesh, 'notebook')
u_s = fine.solve(material, k=1.0, direction=(1.0, 0.0))
coarse = MultiscaleSolver(fine, n_coarse=20, max_modes=16, basis_type=2, progress=None)
u_ms, info = coarse.solve(material, k=1.0, direction=(1.0, 0.0))
print('dofs coarse:', info['dofs_coarse'], 'L2 error:', coarse.error(u_s, u_ms))
"
```

`fine.mesh` — это `FineMesh`: координаты DOF, треугольники, теги, площади,
градиенты, квадратура для правой части, рёбра внешней границы и проверка
согласованности с крупной сеткой `mesh.coarse_of_cell(n_coarse)`.

Полная самопроверка одной командой:

```python
from eem import verify
checks = verify.run_all(fine.mesh, material, k=1.0, direction=(1.0, 0.0))
print(verify.as_table(checks))       # таблица OK/FAIL с числами и допусками
assert verify.all_passed(checks)
```

## Ноутбуки

```bash
docker compose up -d --wait dolfinx-complex
open http://127.0.0.1:8888            # Jupyter Lab (внутри контейнера)
```

* [`notebooks/fem_check.ipynb`](notebooks/fem_check.ipynb) — сетка и
  материалы, мелкое и полное поле, невязка, независимое решение
  DOLFINx/PETSc, сравнение с сохранённым эталоном `gmsfem`, GMsFEM-базис,
  спектр, сходимость по числу мод, свой скан по частоте.
* [`notebooks/dataset_check.ipynb`](notebooks/dataset_check.ipynb) — рецепт и
  план, генерация маленького датасета, поля и split, аудит меток (`eem` и
  независимо `DOLFINx`), крупные поля того же датасета и их ошибки.
* [`notebooks/inference.ipynb`](notebooks/inference.ipynb) — только инференс:
  загрузка запуска, поле по `k`/`θ` (с ползунками `ipywidgets`), сетка
  запросов, необязательная сверка с МКЭ, сохранение `npz`.
* [`notebooks/sno_check.ipynb`](notebooks/sno_check.ipynb) — POD-энкодер
  (ранги, невязка усечения), обучение SNO, качество по split, карты ошибок,
  сравнение с GMsFEM, сохранение и загрузка оператора.
* [`multiscale-sno/multiscale_sno.ipynb`](multiscale-sno/multiscale_sno.ipynb) —
  многомасштабный SNO: POD, число параметров, обучение, сравнение
  активаций `sine`/`gelu`, равный бюджет ветвей, вклад ветвей,
  профили ошибки по `k`/`θ`, таблица и график для трёх диапазонов `k`, инференс.

Без браузера (например, в CI):

```bash
make eem-notebooks
# то же явно:
docker compose exec -T dolfinx-complex python3 -m nbconvert --to notebook --execute \
    --output-dir /tmp/nb eem/notebooks/fem_check.ipynb
```

## Визуализация

```python
from eem import viz
viz.plot_materials(mesh, material, field="alpha", coarse=10)   # + крупная сетка
viz.plot_fields(mesh, {"u_s": u_s, "u_tot": u_tot}, part="real")
viz.plot_error(mesh, u_s, u_ms)                                # карта ошибки
viz.plot_coarse_basis(mesh, space, vertex=55, modes=4)         # моды окрестности
viz.plot_spectrum(space, vertices=[55])                        # локальный спектр
viz.plot_convergence(modes, errors)
viz.save_figure(figure, "figures/fields.png")
```

`part` — `real`, `imag`, `abs` или `angle`; функции возвращают
`matplotlib.figure.Figure` и принимают `ax=`, поэтому панели собираются
вручную. В ноутбуке нужен `%matplotlib inline` (в ноутбуках он уже стоит):
в контейнере переменная `MPLBACKEND=Agg`, и без магии рисунки не попадут в
вывод ячейки.

## Независимая проверка

| Функция | Что проверяет | Типичное значение |
| --- | --- | --- |
| `check_mesh` | площадь 16, граница 16, теги, кратность рёбер | точное |
| `check_mass_matrix` | симметрия, положительность, сумма строк `= area/3` | `1e-14` |
| `check_assembly` | `K, M_n, M_0, S_α, B` против DOLFINx/UFL | `6e-15` |
| `check_rhs` | квадратура Даффи против UFL-формы | `4e-15` |
| `check_operator_symmetry` | `A = Aᵀ` (комплексная симметрия) | точное |
| `check_solution` | `‖Ax − b‖/‖b‖` и конечность поля | `2e-13` |
| `check_vacuum` | при `α = n = 1` рассеянное поле равно нулю | `0` |
| `solve_with_dolfinx` + `check_independent_solution` | задача собрана формами UFL и решена прямым LU в PETSc | `8e-14` |
| `check_against_stored` | совпадение с `gmsfem/results/notebook/fields.npz` | `2e-14` |
| `check_multiscale` | монотонность по `M`, сжатие, совпадение с GMsFEM-эталоном | `2e-12` |
| `check_dataset` | утечка split, конечность полей, метрика | — |
| `label_audit`, `check_label_audit` | пересчёт меток датасета (`eem` = 0 побитово, `DOLFINx` ~`1e-14`) | `1e-14` |
| `solve_with_dolfinx`, `check_independent_solution` | решение через UFL+PETSc другим путём | `8e-14` |

Обучение проверяется отдельно (`eem/tests/test_learning.py`): ортонормальность
POD, тождество `‖u − mean‖² = ‖c‖² + ‖r‖²`, монотонность ошибки по рангу,
формы и число параметров спектральных слоёв (Чебышёв и Фурье), падение потерь
при обучении, совпадение потерь с метрикой поля, эквивалентность `save`/`load`.
`eem/tests/test_readers.py` проверяет читатели сетки: physical surfaces
становятся material tags, сетки gmsh и DOLFINx совпадают с точностью до
перестановки узлов, оператор обоих путей совпадает до `1e-10`, а на эталонной
сетке gmsh-путь воспроизводит сохранённое поле `gmsfem`.

`check_independent_solution` использует другой путь целиком: UFL-формы
вместо элементной сборки и LU в PETSc вместо `scipy.splu`. Совпадение двух
реализаций до машинной точности и есть независимая проверка модели, знаков и
граничного условия.

## Нейрооператор: POD + SNO (encoder → model → decoder)

```python
import eem
dataset = eem.datasets.load_dataset("data/scattering_k0_20")

basis = eem.pod.PODBasis.fit(dataset.u_scat[dataset.split_indices()[0]], rank=24,
                             mass=dataset.mass_matrix)
print(basis.rank, basis.truncation_error())     # сколько мод и какая невязка

operator = eem.models.PODOperator.fit(dataset, eem.models.OperatorConfig(rank=24))
print(operator.evaluate(dataset, "test")["mean"])
operator.save("data/runs/sno_baseline")
```

* **POD-энкодер** — `eem.pod.PODBasis`: `Φ* M Φ = I`, коэффициенты
  `c = Φ* M (u − mean)`, поэтому ошибка поля равна ошибке коэффициентов плюс
  невязка усечения; матрица Грама и моды собираются блоками.
* **SNO-модель** — `eem.sno.SpectralNeuralOperator`: спектральные свёртки,
  диагональные в базисе Чебышёва (или Фурье) **по оси коэффициентов** (не по
  сетке!); параметров `O(width²·modes)`. Это не второй POD: индекс POD-моды
  упорядочен по энергии, поэтому усечение по нему физического смысла не имеет
  — по умолчанию `spectral_modes=None` (то же, что `= rank`, без усечения).
  Абляция по `modes` и вывод — [`manual/main.pdf`](manual/main.pdf), §6.3.
* **Decoder** — обучаемый `Linear` в `(Re, Im)` коэффициентов плюс
  аналитический POD-декодер `mean + Φc`.
* **SVD-базис** — `eem.pod.SVDBasis` и `OperatorConfig(spatial_basis="svd")`:
  раздельные базисы `Re u` и `Im u` (вариант SVD-SNO), ранги компонент
  задаются отдельно (`rank`, `rank_imag`), `center=False` — чистый SVD без
  вычитания среднего. Коэффициенты пакуются в одну комплексную таблицу
  `c = c_re + i c_im`, поэтому модель, декодер и потеря не меняются.
* **Потеря** — `sqrt((‖c − ĉ‖² + ‖r‖²)/‖u‖²)`, то есть ровно метрика поля; шаг
  обучения не зависит от числа узлов.
* **MultiscaleSNO** — `eem.sno.MultiscaleSNO` и
  `OperatorConfig(architecture="multiscale")`: `J` независимых ветвей
  с обучаемыми масштабами входа и весами, общий POD-декодер. Поддерживаются
  `activation="gelu"` (по умолчанию) и `"sine"` (вариант исходной серии).
  Подробности, воспроизведение модели из `multiscale_sample_study`,
  сравнение активаций, численные результаты для `k∈[0,2]`, `[0,6]`, `[0,20]`
  (включая fine-support rank 192: 2,57±0,39 / 2,15±0,47 / 3,13±0,41% у
  eem-модели с нуля на трёх seed и 1,71±0,14 / 1,16±0,16 / 1,88±0,33% у
  highk prior+transfer; метки и POD — highk) и запуск —
  [`multiscale-sno/README.md`](multiscale-sno/README.md).

### Инференс

Инференс — отдельный шаг, ему не нужны ни датасет, ни FEM-окружение (в
процессе после `import eem.models` нет ни `dolfinx`, ни `gmsh`):

```python
import eem
operator = eem.models.PODOperator.load("data/runs/sno_k0_20")
operator(1.5, 0.7)                      # поле u_s на узлах, (n, nodes)
operator.coefficients(1.5, 0.7)         # 24 POD-коэффициента
operator.predict_grid([1.2, 1.5, 1.8], np.linspace(0, 2*np.pi, 8, endpoint=False))
                                        # (3, 8, nodes) — сетка запросов
```

```bash
# бегущая строка инференса: любые k в [0,20] и любые направления
python3 -m eem.models predict --run data/runs/sno_k0_20 \
    --k 0:20:21 --theta 0:6.283185307179586:8 --output tmp/inference.npz

# или по строкам датасета (проверка на test)
python3 -m eem.models predict --run data/runs/sno_k0_20 \
    --dataset data/scattering_k0_20 --split test
```

Каталог запуска самодостаточен: `save` кладёт рядом с весами `geometry.npz`
(узлы и треугольники), поэтому `operator.geometry()` строит карты полей без
датасета; `load_geometry(directory)` читает то же напрямую.

В JupyterLab (`make docker-up` → <http://127.0.0.1:8888>) для этого есть
готовый ноутбук [`notebooks/inference.ipynb`](notebooks/inference.ipynb):
меняете `K_QUERY`/`THETA_QUERY`, получаете поле и коэффициенты; ползунки
`ipywidgets` пересчитывают кадр на месте (≈0,3 мс на поле, 18895 узлов).

`predict` пишет `npz` с ключами `k`, `theta`, `u_scat` (complex128),
`rank`, `pod_truncation` и JSON-сводку в stdout. Время одного поля на CPU —
миллисекунды: 15 запросов × 18895 узлов считаются мгновенно, узкое место —
только декодирование `mean + Φc` (`O(rank·nodes)`).

CLI обучения и оценки:

```bash
make eem-train      # data/scattering_k0_20 → data/runs/sno_k0_20 (150 эпох, ~25 с CPU)
# покомпонентный SVD-базис вместо комплексного POD:
python3 -m eem.models train --spatial-basis svd --rank 24 --rank-imag 24 --output data/runs/svd
python3 -m eem.models train --dataset data/scattering_k0_20 --output data/runs/sno_k0_20
python3 -m eem.models evaluate --dataset data/scattering_k0_20 --run data/runs/sno_k0_20
```

Измеренный baseline (дефолт: `rank=24`, `width=64`, `depth=4`, `modes=24`,
150 эпох, один CPU-поток, `data/scattering_100x8`, три seed): test mean
**0,574 ± 0,027 %** (средние по seed медиана 0,509 %, p95 1,027 %, max
1,789 %) против GMsFEM `n=10, M=16` на тех же 128 запросах — **2,51 %**.
Ошибка POD-проекции при `rank=24` — 0,011 %, невязка усечения — 0,015 %.
Покомпонентный SVD-базис (Re/Im по 24, те же 24 слота): **0,520 %** при
невязке усечения 3,0e-4; без центрирования — 0,639 %; несимметричные ранги
16/32 — 1,05 % (см. методичку, §5.5).
Для усечённого `modes=12` тот же прогон давал 1,5–2,3 % — усечение по индексу
POD-моды вредит, поэтому оно выключено по умолчанию.

## Датасеты в `data/`

```bash
make eem-plan        # план без FEM и записи на диск
make eem-data        # посчитать поля и записать data/scattering_k0_20
make eem-multiscale  # добавить крупные (GMsFEM) поля в том же каталоге
make eem-inspect     # размеры, split, sha256
make eem-test        # тесты пакета
```

По умолчанию: `case=notebook`, `k∈[0,20]`, 100 частот × 8 направлений,
`h=0.04`, `n_coarse=10`, split по частотам 67/17/16. Параметры переопределяются
через `EEM_ARGS`, например
`make eem-data EEM_OUTPUT=data/var_50x8 EEM_ARGS="--medium-mode variable --n-frequencies 50"`.

Внутри — CLI:

```bash
python3 -m eem.datasets plan     --output data/scattering_k0_20
python3 -m eem.datasets generate --output data/scattering_k0_20
python3 -m eem.datasets inspect  --output data/scattering_k0_20
python3 -m eem.datasets multiscale --output data/scattering_k0_20 \
    --n-coarse 10 --max-modes 16 --basis-type 2
```

Раскладка каталога и свойства возобновляемости — в [`data/README.md`](../data/README.md).
Программно:

```python
from eem.datasets import DatasetConfig, generate_dataset, load_dataset
config = DatasetConfig(n_frequencies=50, n_directions=8)   # рецепт
dataset = generate_dataset("data/scattering_50x8", config) # возобновляемо
split = dataset.split_indices()                            # 0=train, 1=val, 2=test
dataset.relative_l2(dataset.u_scat, prediction)            # согласованная L2-ошибка
```

## Проверки

`make eem-test` (`python3 -m unittest discover -s eem/tests`, 24 теста, ~30 с)
проверяет:

* элементную сборку `K`, `M_n`, `M_0`, `S_alpha`, `B` против независимой
  сборки DOLFINx/UFL — расхождение `≤ 1e-14`;
* правую часть на квадратуре Даффи против UFL-формы — `≤ 1e-14`;
* вакуумную среду: `u_s ≡ 0` (нулевой контраст даёт нулевую правую часть);
* воспроизведение сохранённого поля `gmsfem/results/notebook/fields.npz`
  (`k=1`, `d=(1,0)`, эталонная сетка 17549 DOF) — относительная L2-ошибка
  `1.8e-14`;
* GMsFEM-поля репозитория для `n=10/20`, Type 1/2, `M=4/8/16` — ошибка
  `≤ 1e-9` относительно сохранённых массивов;
* монотонное убывание ошибки по числу мод, сжатие крупной системы, наличие
  крупной P1-пролонгации как baseline;
* полный цикл датасета: запись, повторное открытие, продолжение после
  «сбоя», отказ при другом рецепте и при испорченных завершённых полях.
* негативные сценарии проверок: эталон на другой сетке отвергается,
  испорченное поле не проходит независимую сверку, неверная форма массива и
  неизвестная часть поля (`part`) дают `ValueError`;
* `viz.plot_*` работают headless и пишут PNG; `verify.as_table` печатает
  вердикт.

### Масштаб чисел

Эталонная мелкая сетка 17549 DOF, `k=1`, `case=notebook`, ошибка к тому же
мелкому решению (относительная согласованная L2):

| Крупная сетка | Type | M | Неизвестных | Ошибка |
| --- | ---: | ---: | ---: | ---: |
| 10×10 | 1 | 16 | 1936 | 2,46% |
| 10×10 | 2 | 16 | 1936 | 1,05% |
| 20×20 | 1 | 16 | 7056 | 1,23% |
| 20×20 | 2 | 16 | 7056 | 0,35% |

Числа совпадают с [`gmsfem`-результатами](../gmsfem/results/notebook/report.md)
для той же сетки; ошибка «к h/2-эталону» в том отчёте больше, так как там
сравнение идёт с более мелкой сеткой.

## Границы применимости

* Реализация последовательная (Scipy/sparse LU, `COMM_SELF`); MPI не
  используется, `mpirun` с этим пакетом запрещён.
* Поглощающее условие первого порядка на внешней границе; включения не
  доходят до неё, поэтому контрастный граничный член отсутствует.
* Локальные задачи используют `K` (Type 1) или `K - k² M_n` (Type 2);
  при локальном резонансе решатель сообщает об ошибке, а не выдаёт молчаливо
  неверное решение.
* Материалы хранятся по группам частот: в режиме `static` — одна строка,
  в `variable` — своя среда на каждую группу.

См. также: [Многомасштабный SNO — multiscale-sno](multiscale-sno/README.md)

## Коэффициентные SVD-SNO и Multiscale SVD-SNO

Обе модели используют раздельные базисы Re и Im в согласованной массе.
У обычной модели одна ветвь GELU, у многомасштабной восемь синусных ветвей.
Для сравнения на одинаковом разбиении подготовьте базис один раз.

```python
from eem.models import SVDSNOStudy, PODOperator, load_sample_study
from experiments.multiscale_sample_study.dataset import load_dataset, training_view

root = "experiments/multiscale_sample_study"
data = load_dataset(root + "/data")
study = SVDSNOStudy.prepare(training_view(data, 1000), rank=20)
single = study.fit(multiscale=False, seed=11)
multi = study.fit(multiscale=True, seed=11)
multi.save("data/runs/my_ms_svd")
field = PODOperator.load("data/runs/my_ms_svd", device="cpu")(2., 0.)

# Загрузка исходной модели с комплексным POD из сохранённых весов
legacy = load_sample_study(root, 1000, multiscale=True, seed=11)
```

Модели на 53 246 узлах обучены только при θ=0 и k от 0,1 до 4.
Полное воспроизведение из корня проекта требует локальных данных и весов
исходного эксперимента. Скрипты записывают модели в data/runs/svd_sno_study.
Первому скрипту можно передать размеры выборок, второму верхние границы K.

```bash
export PYTHONPATH=.
python eem/multiscale-sno/split_study.py
python eem/multiscale-sno/split_bands.py
python eem/multiscale-sno/replay_sample.py
python eem/multiscale-sno/split_report.py
python -m unittest eem.tests.test_svd_sno
```

Средние по трём инициализациям при N=1000 составили 41,18% и 5,26%
для одной и восьми ветвей. В исходной серии с комплексным POD получены
33,37% и 3,62%. Число ветвей и активация изменены одновременно.
На трёх наборах с восемью направлениями преимущество не повторилось.
