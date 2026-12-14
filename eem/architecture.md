# Архитектура пакета `eem`

Полное описание с формулами и выводами — методичка
[`manual/main.pdf`](manual/main.pdf) (исходник [`manual/main.tex`](manual/main.tex)).
Здесь — карта кода и контракты.

```
eem/
  fem/        readers.py   .msh → массивы (gmsh+physical surfaces, DOLFINx), генерация сеток
              model.py     P1-комплекс: K, M_n, M_0, S_α, B, rhs, материалы, FineMesh
              solver.py    HelmholtzSolver: LU-кэш по (материал, k), локальные задачи
              multiscale.py  GMsFEM: χ, локальный спектр Type 1/2, P, Галёркин
  datasets/   config.py    DatasetConfig, план, валидация рецепта
              generation.py  поля МКЭ, крупные поля, resume по битовой карте
              loading.py   ScatteringData: поля, split, кэш матрицы масс
  pod/        basis.py     PODBasis в массе M: fit/encode/decode/энергия/усечение
              svd.py       SVDBasis: раздельные базисы Re u и Im u (+ load_basis)
  sno/        spectral.py  SpectralConv1d, SNOBlock, SpectralNeuralOperator (torch)
  models/     emd.py       Encoder → SNO → Decoder, PODOperator, обучение, save/load
              __main__.py  CLI: train (--spatial-basis pod|svd) | predict | evaluate
  utils/      core.py      атомарный io, split по группам, seed, окружение
              metrics.py   относительная комплексная P1 L2-ошибка
  viz.py      рисунки: среда, поля, ошибки, базис, спектр, сходимость
  verify.py   независимые проверки: DOLFINx/PETSc-решение, эталоны, аудит меток
```

Зависимости строго в одну сторону: `utils → fem → datasets → pod → sno → models`.
`import eem` ленивый: ни DOLFINx, ни gmsh, ни torch не подгружаются.

## Контракты

| Что | Инвариант |
| --- | --- |
| метрика | `‖e‖_M/‖u‖_M`, `M` — согласованная P1-матрица масс (одна функция на весь пакет) |
| POD / SVD | `Φ*MΦ = I`, `c = Φ*M(u−mean)`, `‖u−mean−Φc‖²_M = ‖c_true−c‖² + ‖r‖²_M`; `SVDBasis` — то же для `Re u` и `Im u` по отдельности (`spatial_basis="svd"`) |
| запрос | `[k̂, cos θ, sin θ, m_1…m_r]`, `k̂ = (k−μ)/σ` по train |
| SNO | свёртка диагональна в базисе Чебышёва/Фурье по оси коэффициентов; `modes = rank` по умолчанию |
| потеря | `mean sqrt((‖c−ĉ‖² + ‖r‖²)/‖u‖²)` — та же величина, что метрика поля |
| split | по группам (частота или среда), утечка = 0 |

## Артефакты

```
data/<dataset>/   config.json, etal.msh, geometry.npz, samples.npz, materials.npz,
                  u_scat.npy, completed.npy, dataset_info.json, multiscale/<spec>/
data/runs/<run>/  pod.npz, model.pt, operator.json, geometry.npz, metrics.json
```

## Инференс

```python
operator = eem.models.PODOperator.load("data/runs/sno")
operator(1.5, 0.7)                       # поле u_s на узлах
operator.predict_grid(ks, thetas)        # (len(ks), len(thetas), nodes)
operator.geometry()                      # узлы/треугольники для рисунков
```

`python3 -m eem.models predict --run data/runs/sno --k 1.0:2.0:11`.
