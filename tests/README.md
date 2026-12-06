# facet test suite

This page shows you how to run the pytest suite of facet, the Facial Action
Coding and Evaluation Toolbox, and what it covers. The test files are named
after the module or behavior they cover, for example `test_metrics.py`,
`test_temporal.py` and `test_bids_processing.py`. `conftest.py` holds the
shared fixtures.

## Test commands

### All tests

Run the suite:

```bash
uv run pytest tests/
```

`pyproject.toml` deselects the integration tests by default
(`-m 'not integration'`). The integration tests download the publication
stimuli from Zenodo, a 147 MB download, about 210 MB once unpacked. Run them
with:

```bash
uv run pytest tests/ -m integration
```

### One test file

Run the tests of one file:

```bash
uv run pytest tests/test_metrics.py
```

### One test

Run a single test:

```bash
uv run pytest tests/test_metrics.py::test_f1_score_follows_its_count_form
```

### Coverage report

Write an HTML coverage report:

```bash
uv run pytest tests/ --cov=facet --cov-report=html
```

## Test coverage

The suite covers the following modules:

### AU detection (`facet.au_detection`)
- Detector classes, their configuration and presets
- AUResult creation
- Standard AU set definitions per detector
- TemporalAUAnalyzer timeseries analysis, including frames without a value
- LandmarkAnalyzer for facial landmark processing
- Inverse affine transformation for pose correction
- Pose-corrected displacement computation
- AUMetrics and DetectorComparison

### BIDS and directory processing (`facet.au_detection.bids_processing`)
- BIDS dataset AU detection pipeline
- Non-BIDS directory video discovery and processing
- JSON sidecar metadata for all output types
- Output filenames (BIDS and non-BIDS)
- Overwrite and skip behavior for existing outputs

### Displacement analysis (`facet.au_detection.displacement_analysis`)
- Displacement matrices from BIDS derivatives
- Pairwise displacement correlations
- Expected-motion ratios

### Command line (`facet.cli`)
- Argument parsing of `detect video`, `detect images`, `detect bids`,
  `detect directory`, `dataset create`, `dataset download` and the four
  `analyze` subcommands
- The analyze commands on generated derivatives
- `detect images` with a stand-in detector, and `detect bids` and
  `detect directory` on inputs without videos
- `python -m facet.cli --help`

### Data utilities (`facet.data`)
- BIDS dataset creation and conversion
- Publication stimuli download from Zenodo
- AU coverage figures

### I/O utilities (`facet.utils`)
- OpenFaceCSVReader for OpenFace 2.x outputs
- AFARMatReader for AFAR MATLAB outputs
- AUResultWriter for CSV, JSON, HDF5 and `.mat` output
- VideoFrameExtractor and BatchVideoProcessor

## Test conventions

1. **Optional dependencies**: to skip a test when an optional dependency is
   absent, such as `h5py` from the `hdf5` extra, use `pytest.importorskip`:
   ```python
   h5py = pytest.importorskip("h5py")
   ```

2. **Fixtures**: take shared fixtures from `conftest.py`:
   ```python
   def test_something(temp_dir):
       # temp_dir is a facet_test directory under the test's tmp_path
       pass
   ```

3. **Naming**: start each test function name with `test_`:
   ```python
   def test_au_detector_initialization():
       pass
   ```

4. **Assertions**: check a specific value in each assertion:
   ```python
   assert result.au_intensity[6] == 0.5
   ```

## Dependencies

The suite needs `pytest`, `numpy`, `Pillow`, `torch`, `py-feat` and facet
with its dependencies. `py-feat` is a dependency of facet and installs `torch`.
`h5py`, from the `hdf5` extra, is optional. Without it, the HDF5 tests are
skipped.

To install facet with the test tools:

```bash
uv pip install -e ".[dev]"
```

## Continuous integration

The tests run on pull requests targeting `main` and on pushes to `main`.
`.github/workflows/ci.yml` runs three jobs: `lint` (flake8 and black over
`facet/`, `tests/` and `examples/`, and codespell), `test`, and
`integration-download`.

## Notes

- **Generated data**: tests use randomly generated data where real images are
  not required
- **Reproducibility**: `conftest.py` resets the random seeds before each test
- **Temporary files**: `conftest.py` points `tempfile.tempdir` at each test's
  `tmp_path`, so the files the code under test creates through `tempfile`
  land there
