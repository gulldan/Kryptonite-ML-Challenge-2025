**English** · [Русский](README.ru.md)

# Kryptonite ML Challenge 2025 · Face verification

How does a face comparison model perform when the test set includes manipulated images? For each pair, our team produced one similarity score. The organizers evaluated those scores against their labels. The results apply to this challenge dataset and do not establish how the model would perform on a different population or a new manipulation technique.

**Team Kvadriceps · Fifth place**

Maksim Kleshchenok worked on MLOps. [Team roles on slide 2](https://github.com/gulldan/Kryptonite-ML-Challenge-2025/blob/84065cfba71cd4848a1a45c188715b380aba28fb/%D0%BF%D1%80%D0%B5%D0%B7%D0%B5%D0%BD%D1%82%D0%B0%D1%86%D0%B8%D1%8F.pdf#page=2)

![Distribution of cosine scores for the submitted pairs. The largest group contains 53,009 pairs with scores of 0.995 or higher.](docs/preview/scores-en.png)

In the [submitted CSV](submission.csv), **53,009 of 161,191 pairs** scored at least 0.995. Each bar spans 0.005. The last includes values just over 1 from the file. This chart shows how the model scored pairs. Measuring errors requires the labels held by the organizers.

## Reading the result

Our [original technical notes](TECHNICAL.ru.md) report an equal error rate (EER) of **0.0749** on the public evaluation. This is the point where the rates of falsely accepting and falsely rejecting a match are approximately equal. Lower is better. The earlier figure of 0.056 used a different scoring rule, so the two values are not directly comparable.

## Check the submission without a GPU

The [test list](test.csv) contains **322,382 rows**. Every two consecutive rows form one pair with the same `label`. The [saved submission](submission.csv) contains **161,191 rows**, one per pair. Each `pair_id` is an eight-digit string. The `similarity` field is a cosine score, not a probability that an image is synthetic.

From the repository root, this checks every pair ID against the saved predictions. It reads only the two CSV files.

```bash
uv run --no-project python - <<'PY'
import csv
from itertools import zip_longest

with open("test.csv", newline="") as test, open("submission.csv", newline="") as result:
    rows = csv.DictReader(test)
    seen = set()
    for left, right, score in zip_longest(rows, rows, csv.DictReader(result)):
        assert left and right and score
        pair = score["pair_id"]
        assert left["label"].zfill(8) == right["label"].zfill(8) == pair
        assert pair not in seen
        seen.add(pair)
    print(len(seen), "pairs")
PY
```

Expected output is `161191 pairs`. Recomputing EER also requires the organizers' match labels.

## How the team built it

- [Training](train.py) and [ONNX export](export_onnx.py) produce a model that represents each image as a vector.
- [Prediction](predict.py) compares adjacent vectors by cosine similarity. Sorting the test rows independently can change the pairs.
- [Evaluation](eer.py) contains the error-rate calculation. The [original team notes · Russian](TECHNICAL.ru.md) cover the training experiments and Docker scripts.

The repository includes [model files](checkpoints/). The challenge image collection is separate. Use only data you are authorized to process for face comparison and respect the competition's data terms.

[Slides · PDF, Russian](презентация.pdf) · [Team report and slides · Google Drive](https://drive.google.com/drive/folders/10iGFDmXZ_SVhkvLpsYNfByrnBhIFIW4E) · [Original challenge brief · Russian](README_original.md)
