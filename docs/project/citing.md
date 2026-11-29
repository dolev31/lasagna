# Citing Lasagna

If you publish work that uses Lasagna, please cite it. GitHub renders
[CITATION.cff](https://github.com/anonymous/lasagna/blob/main/CITATION.cff) as a
ready-made entry.

## The paper

The paper is under anonymous review.

```bibtex
@misc{anonymous2026retrieval,
  title         = {Retrieval Augmented Generation Compositionality},
  author        = {Anonymous Authors},
  year          = {2026},
  note          = {Under anonymous review}
}
```

## The software

The DOI [10.5281/zenodo.0000001](https://doi.org/10.5281/zenodo.0000001) names
every version of the software and resolves to the latest one. Each release also has
its own DOI on Zenodo.

## Publish the bundle with your number

If you report a number from the evaluation harness, publish its results bundle
with it:

```bash
lasagna results bundle results.json -o run.json
```

The bundle carries what a reader needs to decide whether your number and theirs
measure the same thing. See [comparability and provenance](../concepts/comparability.md).
