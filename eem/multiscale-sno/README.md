# eem.multiscale-sno — SNO поверх невязки GMsFEM

Исполняемый конвейер: оператор нейросетевой модели обучается не на самом
рассеянном поле, а на **невязке** крупномасштабного решения
(GMsFEM, `basis_type=1`) относительно FEM-эталона. Предсказанная моделью
величина — поправка к крупному полю, а не полное поле.

## Запуск

Из корня репозитория:

```bash
# полный прогон (по умолчанию датасет data/scattering_k0_20, k = 0..20, n_coarse = 10)
python -m eem.multiscale-sno.run

# явные пути и число эпох
python -m eem.multiscale-sno.run \
    --dataset data/scattering_k0_20 \
    --output data/runs/multiscale_sno_k0_20 \
    --epochs 150

# быстрый прогон: отдельные пути, 8 частот × 2 направления,
# n_coarse=4, h=0.1, rank=4, epochs=3
python -m eem.multiscale-sno.run --quick
```

Каталоги `--dataset` / `--output` создаются и достраиваются автоматически
(`generate_dataset`, `generate_multiscale_fields` возобновляемы). Для `--quick`
используются фиксированные отдельные пути `data/scattering_k0_20_quick` и
`data/runs/multiscale_sno_k0_20_quick`.

## Что происходит внутри

1. `generate_dataset(path, DatasetConfig())` — датасет FEM (при `DatasetConfig()`
   по умолчанию `k_range=(0, 20)`, `n_coarse=10`), возвращается `ScatteringData`.
2. `generate_multiscale_fields(path, n_coarse=..., max_modes=16, basis_type=1)` —
   крупные поля GMsFEM в папке `<dataset>/multiscale/<spec>/` с `u_scat.npy`.
3. Цель обучения: `dataclasses.replace(ds, u_scat=ds.u_scat - coarse)` — невязка.
4. `PODOperator.fit(residual_dataset, OperatorConfig(rank=..., epochs=...))`,
   сохранение — `operator.save(output)` (в `--output` также кладётся `report.json`).

## Метрики

В `report.json` и в консоль выводятся **средние относительные L2-ошибки тестовой
выборки** (`ds.split_indices()[2]`, эталон — FEM, масса P1 — `ds.relative_l2`):

- `baseline_mean_relative_l2` — крупное решение GMsFEM;
- `corrected_mean_relative_l2` — крупное решение + поправка SNO.

Отдельно контролируется случай **точного нуля при k = 0**: рассеянное поле
тождественно равно нулю, поэтому для этих образцов проверяется
`max|corrected| ≈ 0`, а в среднее относительные ошибки они не включаются
(деление на нулевую норму вырождено).

## Использование сохранённой поправки

Сохранённый оператор предсказывает поправку; полное поле = крупное + поправка:

```python
from eem.models import PODOperator
from eem.datasets import load_dataset
import numpy as np

operator = PODOperator.load("data/runs/multiscale_sno_k0_20")
ds = load_dataset("data/scattering_k0_20")

spec_dir = ds.directory / "multiscale" / "n10_t1_m16"   # см. report.json: multiscale_spec
coarse = np.load(spec_dir / "u_scat.npy", mmap_mode="r")

test = ds.split_indices()[2]
correction = operator.predict_dataset(ds, indices=test)   # (len(test), ndofs), complex
corrected = coarse[test] + correction                      # предсказанное поле
err = ds.relative_l2(ds.u_scat[test], corrected)
```

Инференс без датасета — по запросу `(k, theta)`: поправка `operator(k, theta)`
прибавляется к крупному полю, найденному `MultiscaleSolver` для той же спецификации.
