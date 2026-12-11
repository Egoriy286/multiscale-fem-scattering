# data/: сгенерированные датасеты решений МКЭ

Каталог для локальных артефактов пакета [`eem`](../eem/README.md). Содержимое
(кроме этого файла) не коммитится: поля можно пересчитать из рецепта.

## Создание

```bash
make docker-up
make eem-data        # data/scattering_100x8: 100 частот × 8 направлений
make eem-multiscale  # крупные GMsFEM-поля в тот же каталог
make eem-inspect
```

Или напрямую в контейнере:

```bash
docker compose exec -T dolfinx-complex python3 -m eem.datasets generate \
    --output data/scattering_100x8 --n-frequencies 100 --n-directions 8
```

Перед расчётом полезно посмотреть план (не требует FEM):

```bash
python3 -m eem.datasets plan --output data/scattering_100x8 --n-frequencies 100
```

## Раскладка каталога

| Файл | Содержимое |
| --- | --- |
| `config.json` | рецепт `DatasetConfig`: режим среды, частоты, направления, `h`, `n_coarse`, seed, split |
| `etal.msh` | мелкая сетка, на которой посчитаны поля (согласована с крупной) |
| `etal.mesh_info.json` | параметры и sha256 сетки (пишет `gmsfem.geometry`) |
| `geometry.npz` | `dof_coords`, `triangles`, `cell_tags`, `etal_circles` |
| `samples.npz` | `k0`, `theta`, `split`, `medium_id`, `frequency_id` |
| `materials.npz` | `alpha_nodes`, `n_nodes`, `alpha_cells`, `n_cells` — по группам |
| `u_scat.npy` | `(samples, nodes)` `complex128`, рассеянное поле `u_s` |
| `completed.npy` | битовая карта завершённых групп частот |
| `dataset_info.json` | размеры, split, диагностика солвера, sha256 всех файлов |
| `multiscale/<spec>/` | крупные решения (`u_scat.npy`, `completed.npy`, `info.json`) для `n10_t2_m16` и т. п. |
| `runs/<run>/` | обученные операторы (`pod.npz`, `model.pt`, `operator.json`, `metrics.json`) |

`split` — 0 / 1 / 2 (train / validation / test). В режиме `static` split
делается по частотам, в `variable` — по средам, поэтому одна частота или одна
среда никогда не попадает в разные split.

## Возобновляемость и целостность

* Поля пишутся в `u_scat.npy` (memmap) по группам частот; бит в
  `completed.npy` ставится только после `flush()` группы.
* `dataset_info.json` появляется только после завершения всех групп; до этого
  `eem.datasets.load_dataset` отказывается открывать каталог.
* Повторный запуск с тем же рецептом продолжает расчёт, с другим рецептом —
  завершается ошибкой. `dataset_info.json` содержит sha256 сетки, геометрии,
  запросов, материалов и полей.

## Чтение

```python
from eem.datasets import load_dataset
dataset = load_dataset("data/scattering_100x8")
train, validation, test = dataset.split_indices()
u_s = dataset.u_scat[train]                     # memmap, без копирования
total = dataset.total_field(0)                  # u_s + exp(i k d·x)
error = dataset.relative_l2(dataset.u_scat, prediction)
neural = dataset.to_neural_dataset()            # совместимость с neural_operator
```

Метрика — относительная комплексная P1 L2-норма с согласованной матрицей масс
`M`: `sqrt((a-b)* M (a-b)) / sqrt(b* M b)`, то есть та же ошибка, что в
нейрооператорных экспериментах проекта.

Аудит меток (пересчёт с нуля, включая независимое решение DOLFINx/PETSc):

```python
from eem import verify
audit = verify.label_audit(dataset, indices=[0, 1, 2], independent=True)
print(audit["max_eem_error"], audit["max_dolfinx_error"])
print(verify.check_label_audit(dataset, max_samples=8).line())
```

Пошагово — в ноутбуке [`eem/notebooks/dataset_check.ipynb`](../eem/notebooks/dataset_check.ipynb);
он же создаёт демонстрационный каталог `data/notebook_demo` и крупные поля
`data/notebook_demo/multiscale/n10_t2_m8/`.
