# silver-torch

Go from rows to a trained PyTorch model without writing the loop, and without letting test data leak into training.

```bash
pip install 'silver-torch[pytorch]' numpy
```

## Train on a table

```python
import random
from silver_torch import (
    SilverPreprocessSpec, SilverTorchPipeline, SilverTrainer, TrainingConfig, build_tabular_model,
)

rows = []
for _ in range(500):
    city = random.choice(["Dallas", "Austin", "Houston"])
    age = random.randint(18, 80)
    rows.append({"age": age, "city": city, "bought": int(city == "Austin" or age > 60)})
train, validation = rows[:400], rows[400:]

pipeline = SilverTorchPipeline(SilverPreprocessSpec(
    "customers", features=("age", "city"), categorical=("city",), label="bought", missing="mean",
)).fit(train)

model = build_tabular_model(pipeline.input_width, output_size=2)
trainer = SilverTrainer(model, TrainingConfig(epochs=20, learning_rate=0.01))
result = trainer.fit(pipeline.dataloader(train), pipeline.dataloader(validation))
loss, accuracy = trainer.evaluate(pipeline.dataloader(validation))
print(result.best_epoch, round(accuracy, 2))
```

`fit()` learns averages and categories from the training rows only, then reuses them everywhere else. Learning them from all the rows is a common way to leak.

The trainer stops early, keeps the best version of the model, picks a GPU if you have one, and stops if the loss stops being a real number.

Save the pipeline with your model, so new data is prepared the same way: `pipeline.save("pipeline.json")`.

## See what each layer is doing

```python
import torch
from silver_torch import build_tabular_model, inspect_model

model = build_tabular_model(input_size=4, output_size=2)
for layer in inspect_model(model, torch.randn(32, 4)).layers:
    print(layer.name, layer.layer_type, layer.output_shape, layer.parameters, layer.activation_zero_fraction)
```

This works on your own models too. A layer that is almost all zeros has stopped learning.

## Limits

- `build_tabular_model` is a small neural network for tables. On many tables, gradient boosting (XGBoost, LightGBM) will beat it, so try that as well.
- All rows are held in memory.

Part of [Silver](https://github.com/adfgdartec/silver-lang). Apache 2.0.
