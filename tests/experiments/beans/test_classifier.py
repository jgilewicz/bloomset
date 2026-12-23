from pathlib import Path

from torchvision.datasets import ImageFolder

from experiments.beans.classifier import Classifier, Transforms


def test_classifier_trains_exact_steps_and_reports_them(
    beans_folder: Path,
) -> None:
    dataset = ImageFolder(beans_folder, Transforms.base())
    logged: list[tuple[int, float, float]] = []
    accuracy = Classifier("cpu", steps=3).train(
        dataset, dataset, lambda *row: logged.append(row)
    )
    assert 0.0 <= accuracy <= 1.0
    assert [row[0] for row in logged] == [3]
    assert logged[0][2] == accuracy
