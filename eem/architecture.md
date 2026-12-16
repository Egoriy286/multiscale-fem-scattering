# Архитектура пакета `eem`

Полное описание с формулами и выводами — методичка
[`manual/main.pdf`](manual/main.pdf), версия 1.0
(исходник [`manual/main.tex`](manual/main.tex)).
Здесь — карта кода и контракты.

```
eem/
  fem/        readers.py   .msh → массивы (gmsh+physical surfaces, DOLFINx), генерация сеток
              model.py     P1-комплекс: K, M_n, M_0, S_α, B, rhs, материалы, FineMesh
              solver.py    HelmholtzSolver: LU-кэш по (материал, k), локальные задачи
              multiscale.py  устарел: вынесен в пакет eem/gmsfem/ (см. ниже)
  gmsfem/     multiscale.py  GMsFEM поверх eem.fem: χ, спектр Type 1/2, P, Галёркин
  datasets/   config.py    DatasetConfig, план, валидация рецепта
              generation.py  поля МКЭ, крупные поля, resume по битовой карте
              loading.py   ScatteringData: поля, split, кэш матрицы масс
  pod/        basis.py     PODBasis в массе M: fit/encode/decode/энергия/усечение
              svd.py       SVDBasis: раздельные базисы Re u и Im u (+ load_basis)
  sno/        spectral.py  SpectralConv1d, SNOBlock, SpectralNeuralOperator (torch)
              multiscale.py  MultiscaleSNO: J ветвей с обучаемыми масштабами
  models/     emd.py       Encoder → SNO → Decoder, PODOperator, обучение, save/load
              __main__.py  CLI: train (--spatial-basis pod|svd) | predict | evaluate
  utils/      core.py      атомарный io, split по группам, seed, окружение
              metrics.py   относительная комплексная P1 L2-ошибка
  viz.py      рисунки: среда, поля, ошибки, базис, спектр, сходимость
  verify.py   независимые проверки: DOLFINx/PETSc-решение, эталоны, аудит меток
  multiscale-sno/  проект Multiscale SNO: README, run.py, bands.py, fine_protocol.py,
                   fine_multiseed.py, fine_diagnostics.py, ноутбук
```

> **Примечание.** Модуль `fem/multiscale.py` заменён пакетом
> [`eem/gmsfem/`](gmsfem/__init__.py) (тот же API: `build_coarse_space`,
> `MultiscaleSolver`, `solve_reduced` и др.); `fem/multiscale.py` сохранён
> только для совместимости старых сценариев и более не развивается.
> Напоминание о физике: при `k = 0` рассеяние отсутствует — падающая плоская
> волна превращается в константу, поле рассеяния тождественно равно нулю, и
> такая частота не несёт информации об операторе. При больших `k` (верхняя
> граница `k_range`, вплоть до 20) решение быстро осциллирует, и сетка `h`
> должна убегать вперёд по `k`, иначе фиксированная сетка перестаёт
> гарантировать сходимость — сходимая оценка по сетке здесь не универсальна.

Зависимости строго в одну сторону: `utils → fem → datasets → pod → sno → models`.
`import eem` ленивый: ни DOLFINx, ни gmsh, ни torch не подгружаются.

## Контракты

| Что | Инвариант |
| --- | --- |
| метрика | `‖e‖_M/‖u‖_M`, `M` — согласованная P1-матрица масс (одна функция на весь пакет) |
| POD / SVD | `Φ*MΦ = I`, `c = Φ*M(u−mean)`, `‖u−mean−Φc‖²_M = ‖c_true−c‖² + ‖r‖²_M`; `SVDBasis` — то же для `Re u` и `Im u` по отдельности (`spatial_basis="svd"`) |
| запрос | `[k̂, cos θ, sin θ, m_1…m_r]`, `k̂ = (k−μ)/σ` по train |
| SNO | свёртка диагональна в базисе Чебышёва/Фурье по оси коэффициентов; `modes = rank` по умолчанию |
| MultiscaleSNO | `Σ_j γ_j F_j(s_j z)`; общий POD-декодер, выходной масштаб по train, потеря та же |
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
operator = eem.models.PODOperator.load("data/runs/sno_k0_20")
operator(1.5, 0.7)                       # поле u_s на узлах
operator.predict_grid(ks, thetas)        # (len(ks), len(thetas), nodes)
operator.geometry()                      # узлы/треугольники для рисунков
```

`python3 -m eem.models predict --run data/runs/sno_k0_20 --k 0:20:21`.
