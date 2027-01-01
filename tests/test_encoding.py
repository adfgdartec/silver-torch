import json

import pytest

torch = pytest.importorskip("torch")

from silver_torch import SilverPreprocessSpec, SilverTorchPipeline  # noqa: E402

ROWS = [
    {"x": 1.0, "city": "A", "y": 0}, {"x": 2.0, "city": "B", "y": 1},
    {"x": 3.0, "city": "C", "y": 0}, {"x": 4.0, "city": "A", "y": 1},
]


def fitted(**options):
    spec = SilverPreprocessSpec("t", ("x", "city"), "y", categorical=("city",), **options)
    return SilverTorchPipeline(spec).fit(ROWS)


def test_each_category_gets_its_own_input():
    pipeline = fitted()
    features, _ = pipeline.transform([*ROWS, {"x": 1.0, "city": "never seen", "y": 0}])
    assert pipeline.input_width == features.shape[1] == pipeline.plan().input_shape[0] == 4
    assert features[:, 1:].tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 0, 0]]


def test_index_encoding_and_old_saved_pipelines_are_unchanged(tmp_path):
    pipeline = fitted(encoding="index")
    features, _ = pipeline.transform(ROWS)
    assert features[:, 1].tolist() == [1, 2, 3, 1]
    path = tmp_path / "pipeline.json"
    pipeline.save(str(path))
    saved = json.loads(path.read_text())
    del saved["spec"]["encoding"]
    path.write_text(json.dumps(saved))
    assert torch.equal(SilverTorchPipeline.load(str(path)).transform(ROWS)[0], features)


def test_nan_counts_as_missing():
    pipeline = fitted(missing="mean")
    features, _ = pipeline.transform([{"x": float("nan"), "city": "A", "y": 0}])
    assert features[0, 0].item() == pytest.approx(0.0)


@pytest.mark.parametrize("drop_last,sizes", [(False, [3, 1]), (True, [3])])
def test_loader_covers_every_row_once_and_repeats_with_the_seed(drop_last, sizes):
    def run():
        loader = fitted(batch_size=3, drop_last=drop_last).dataloader(ROWS)
        assert len(loader) == len(sizes)
        return [batch for batch in loader]

    first, second = run(), run()
    assert [len(labels) for _, labels in first] == sizes
    assert all(torch.equal(a[0], b[0]) for a, b in zip(first, second))
    if not drop_last:
        seen = torch.cat([features[:, 0] for features, _ in first])
        assert sorted(seen.tolist()) == sorted(fitted().transform(ROWS)[0][:, 0].tolist())
