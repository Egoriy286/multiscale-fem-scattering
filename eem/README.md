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

Вывод и предположения — в [`gmsfem/docs/method.md`](../gmsfem/docs/method.md).
Нумерация тегов материалов и CAD совпадают с `gmsfem`, поэтому числа
сравнимы с сохранёнными экспериментами проекта.

## Состав

| Модуль | Содержимое |
| --- | --- |
| [`fem/model.py`](fem/model.py) | сетка `FineMesh`, материалы `MaterialField`, элементные матрицы, правая часть, `FineScaleProblem` |
| [`fem/solver.py`](fem/solver.py) | `HelmholtzSolver` (LU-кэш по паре материал/частота), локальные задачи, L2-нормы |
| [`fem/multiscale.py`](fem/multiscale.py) | функции разбиения `χ`, спектральный базис Type 1/2, пролонгация `P`, Галёркин |
| [`fem/mesh.py`](fem/mesh.py) | генерация/кэш сеток из `gmsfem/geo/scattering.geo`, копия эталонной сетки |
| [`datasets/`](datasets) | рецепт, планирование, генерация, загрузка и инспекция датасетов |
| [`viz.py`](viz.py) | рисунки: материалы, поля, ошибки, крупный базис, спектр, сходимость |
| [`verify.py`](verify.py) | независимые проверки: DOLFINx/PETSc-решение, невязки, эталоны, аудит меток |
| [`notebooks/`](notebooks) | ноутбуки для самопроверки: `fem_check.ipynb`, `dataset_check.ipynb` |

Тяжёлые зависимости (`dolfinx`, `gmsh`, `petsc4py`) подключаются лениво:
импорт пакета и планирование датасета работают без FEM-окружения.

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

`check_independent_solution` использует другой путь целиком: UFL-формы
вместо элементной сборки и LU в PETSc вместо `scipy.splu`. Совпадение двух
реализаций до машинной точности и есть независимая проверка модели, знаков и
граничного условия.

## Датасеты в `data/`

```bash
make eem-plan        # план без FEM и записи на диск
make eem-data        # посчитать поля и записать data/scattering_100x8
make eem-multiscale  # добавить крупные (GMsFEM) поля в том же каталоге
make eem-inspect     # размеры, split, sha256
make eem-test        # тесты пакета
```

По умолчанию: `case=notebook`, `k∈[1,2]`, 100 частот × 8 направлений,
`h=0.04`, `n_coarse=10`, split по частотам 67/17/16. Параметры переопределяются
через `EEM_ARGS`, например
`make eem-data EEM_OUTPUT=data/var_50x8 EEM_ARGS="--medium-mode variable --n-frequencies 50"`.

Внутри — CLI:

```bash
python3 -m eem.datasets plan     --output data/scattering_100x8
python3 -m eem.datasets generate --output data/scattering_100x8
python3 -m eem.datasets inspect  --output data/scattering_100x8
python3 -m eem.datasets multiscale --output data/scattering_100x8 \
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
