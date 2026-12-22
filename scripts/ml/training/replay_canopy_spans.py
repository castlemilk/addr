"""Independent reload of the three saved models and all three generations of scored output."""

from . import grade_canopy_spans as grade
from .reserve_canopy_spans import read


def main():
    final = grade.final
    stage = final.stage
    first = stage.first
    for run, src in [(first, first.PRED), (stage, stage.DRAW), (final, final.FINAL)]:
        if run.predict() != read(src):
            raise ValueError(f"Prediction drift {src}")
        print("Repeated", src)
    for module, items, metrics in [
        (grade.compare, grade.compare.RESULT, grade.compare.REPORT),
        (grade, grade.ITEMS, grade.REPORT),
    ]:
        a, b = module.assess()
        if a != read(items) or b != read(metrics):
            raise ValueError(f"Score drift {items}")
    print("Reproduced all predictions and comparisons")


if __name__ == "__main__":
    main()
