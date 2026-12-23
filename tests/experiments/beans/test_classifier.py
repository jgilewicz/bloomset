from pathlib import Path

from torchvision.datasets import ImageFolder

from experiments.beans.classifier import Classifier, Transforms


def test_classifier_trains_one_epoch_and_reports_it(beans_folder: Path) -> None:
    dataset = ImageFolder(beans_folder, Transforms.base())
    epochs: list[tuple[int, float, float]] = []
    accuracy = Classifier("cpu", epochs=1).train(
        dataset, dataset, lambda *row: epochs.append(row)
    )
    assert 0.0 <= accuracy <= 1.0
    assert len(epochs) == 1 and epochs[0][0] == 0
    assert epochs[0][2] == accuracy
