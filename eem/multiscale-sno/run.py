"""Исполняемый конвейер обучения SNO-оператора поверх невязки крупномасштабного решения.

Запуск из корня репозитория::

    python -m eem.multiscale-sno.run
    python -m eem.multiscale-sno.run --dataset data/scattering_k0_20 \
        --output data/runs/multiscale_sno_k0_20 --epochs 150
    python -m eem.multiscale-sno.run --quick

Схема:

1. загрузить/достроить датасет рассеяния (FEM, ``DatasetConfig`` по умолчанию:
   ``k_range=(0, 20)``, ``n_coarse=10``);
2. пересчитать те же запросы крупным решателем (GMsFEM) — получить папку с
   ``u_scat.npy`` (крупные поля);
3. цель обучения — невязка ``u_scat - coarse``;
4. обучить ``PODOperator`` на невязке, сохранить в ``--output``;
5. на тестовой выборке сравнить крупное поле и поправку крупное+SNO с FEM
   (относительная L2-ошибка, согласованная с массой P1).

Обученный оператор предсказывает поправку к крупному решению; чтобы получить
полное поле, сложите его с крупным полем соответствующей спецификации.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from eem.datasets import (DatasetConfig, ScatteringData, generate_dataset,
                          generate_multiscale_fields)
from eem.models import OperatorConfig, PODOperator

LABEL = "u_scat.npy"
DEFAULT_MAX_MODES = 16


def quick_config(base: DatasetConfig) -> DatasetConfig:
    """Быстрый режим: 8 частот × 2 направления, грубая сетка, малая модель."""
    return replace(base, n_frequencies=8, n_directions=2, h=0.1, n_coarse=4)


def load_coarse(dataset_dir: Path, spec_dir: Path) -> np.ndarray:
    """Крупные поля GMsFEM (memmap, complex128) той же раскладки, что и FEM."""
    return np.asarray(np.load(spec_dir / LABEL, mmap_mode="r", allow_pickle=False))


def evaluate(ds: ScatteringData, coarse: np.ndarray, correction: np.ndarray,
             test: np.ndarray) -> dict:
    """Средние относительные L2-ошибки тестовых выборок: базовой и исправленной.

    ``k = 0`` проверено отдельно: рассеянное поле тождественно равно нулю,
    поэтому проверка «нулевой ошибки» делается по модулю поля, а не через
    относительную ошибку (деление на норму нуля вырождено).
    """
    truth = np.asarray(ds.u_scat[test])
    corrected = coarse[test] + correction
    baseline = np.asarray(ds.relative_l2(truth, coarse[test]))
    corrected_err = np.asarray(ds.relative_l2(truth, corrected))

    zero = test[ds.k0[test] == 0.0]
    exact_zero = None
    if len(zero):
        exact_zero = float(np.max(np.abs(corrected[np.isin(test, zero)])))

    keep = ds.k0[test] != 0.0  # k = 0 исключён из средних: true-поле = 0
    return {
        "test_samples": int(len(test)),
        "k0_zero_samples": int(len(zero)),
        "k0_zero_max_abs_corrected": exact_zero,
        "baseline_mean_relative_l2": float(np.mean(baseline[keep])) if keep.any() else None,
        "corrected_mean_relative_l2": float(np.mean(corrected_err[keep])) if keep.any() else None,
        "baseline_by_frequency": [float(v) for v in baseline[keep]] if keep.any() else [],
        "corrected_by_frequency": [float(v) for v in corrected_err[keep]] if keep.any() else [],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="SNO-оператор, обученный на невязке GMsFEM (u_fem - u_coarse).")
    parser.add_argument("--dataset", type=Path, default=Path("data/scattering_k0_20"),
                        help="каталог датасета FEM (генерируется при отсутствии)")
    parser.add_argument("--output", type=Path, default=Path("data/runs/multiscale_sno_k0_20"),
                        help="каталог сохранения обученного оператора и отчёта")
    parser.add_argument("--epochs", type=int, default=150, help="эпохи обучения")
    parser.add_argument("--quick", action="store_true",
                        help="быстрый прогон: отдельные пути, 8 частот × 2 направления, "
                             "n_coarse=4, h=0.1, rank=4, epochs=3")
    args = parser.parse_args(argv)

    quick = bool(args.quick)
    dataset_dir = Path("data/scattering_k0_20_quick") if quick else args.dataset
    output_dir = Path("data/runs/multiscale_sno_k0_20_quick") if quick else args.output
    rank = 4 if quick else 24
    epochs = 3 if quick else args.epochs
    n_coarse = 4 if quick else 10
    max_modes = DEFAULT_MAX_MODES

    config = quick_config(DatasetConfig()) if quick else DatasetConfig()

    print(f"[1/4] Датасет: {dataset_dir} (k_range={config.k_range}, n_coarse={config.n_coarse})")
    ds = generate_dataset(dataset_dir, config)
    train, validation, test = ds.split_indices()

    print(f"[2/4] Крупное решение GMsFEM (n_coarse={n_coarse}, max_modes={max_modes}, basis_type=1)")
    spec_dir = generate_multiscale_fields(dataset_dir, n_coarse=n_coarse,
                                          max_modes=max_modes, basis_type=1)
    coarse = load_coarse(dataset_dir, spec_dir)

    print(f"[3/4] Невязка и обучение PODOperator (rank={rank}, epochs={epochs})")
    residual_dataset = replace(ds, u_scat=np.asarray(ds.u_scat) - coarse)
    operator = PODOperator.fit(residual_dataset, OperatorConfig(rank=rank, epochs=epochs))

    print(f"[4/4] Оценка на тесте и сохранение в {output_dir}")
    correction = operator.predict_dataset(ds, indices=test)
    report = evaluate(ds, coarse, correction, test)
    report.update({
        "dataset": str(dataset_dir),
        "output": str(output_dir),
        "multiscale_spec": spec_dir.name,
        "rank": rank,
        "epochs": epochs,
        "n_coarse": n_coarse,
        "h": config.h,
        "operator_save": str(operator.save(output_dir)),
        "reuse": f"PODOperator.load({output_dir}); corrected = coarse + operator.predict_dataset(ds, idx)",
    })
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Тест (относительная L2-ошибка, FEM-эталон) ===")
    print(f"  выборка test: {report['test_samples']} образцов, k=0 образцов: "
          f"{report['k0_zero_samples']}")
    if report["k0_zero_samples"]:
        print(f"  точный ноль при k=0: max|corrected| = {report['k0_zero_max_abs_corrected']:.3e}")
    print(f"  baseline (GMsFEM):            mean L2 = "
          f"{report['baseline_mean_relative_l2']:.4%}")
    print(f"  corrected (GMsFEM + SNO):     mean L2 = "
          f"{report['corrected_mean_relative_l2']:.4%}")
    print(f"\nОтчёт: {output_dir / 'report.json'}")


if __name__ == "__main__":
    main()
