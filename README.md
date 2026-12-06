# facet

**FACET: Facial Action Coding and Evaluation Toolbox**

[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![License: BSD 3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)
[![docs](https://img.shields.io/github/actions/workflow/status/VCCN-lab/facet/docs.yml?branch=main&label=docs)](https://github.com/VCCN-lab/facet/actions/workflows/docs.yml)
[![CI](https://img.shields.io/github/actions/workflow/status/VCCN-lab/facet/ci.yml?branch=main&label=CI)](https://github.com/VCCN-lab/facet/actions/workflows/ci.yml)

facet is a Python package that detects facial action units (AUs) and analyzes
them. You run five AU detectors (OpenFace 2.x, OpenFace 3.0, py-feat, PyAFAR
and the AFAR MATLAB toolbox) through one Python API and one command line.
facet analyzes their output over time, across detectors and against ground
truth.

## Features

- **Detection**: one `AUDetector` interface over five detectors, for videos
  (MP4, AVI, MOV and others) and images (JPG, PNG, TIFF and others). Each frame
  is an `AUResult` with AU presence, intensity, landmarks, head pose and
  detection confidence, where the detector provides them
- **BIDS derivatives**: TSVs for a BIDS dataset or a directory of videos, with
  presence, intensity on the detector's native scale, a copy rescaled to 0-1,
  and the landmarks, head pose and emotion each detector writes
- **Temporal analysis**: onsets, offsets, apexes, durations, activation
  patterns (micro, macro, sustained) and lagged cross-correlation between AUs
- **Pose correction**: landmark displacement with head motion removed, compared
  across avatars or recordings
- **Comparison and metrics**: per-AU Spearman correlations and dissimilarity
  matrices between detectors, and F1, ROC AUC and ICC against ground truth
- **Visualization**: AU timeseries, heatmaps and detector agreement plots
- **Publication dataset**: Zenodo download of the publication clips, with
  checksums verified
- **Reproducing the publication**: the paper's frame-wise classification,
  temporal alignment and expected-motion ratio, with its reference results
  fetched from GitHub and compared in a [walkthrough](https://VCCN-lab.github.io/facet/usage/reproducing.html)
- **File formats**: CSV, JSON, HDF5 and MATLAB `.mat` writers, and readers for
  OpenFace CSV and AFAR `.mat` output
- **Software containers**: recipes for Podman, Docker and Apptainer

## Detectors

| Detector | AUs | Landmarks | Status | Setup |
|---|---|---|---|---|
| [OpenFace 2.x](https://VCCN-lab.github.io/facet/detectors/openface2.html) | 18 | 68 (2D and 3D) | Stable | A compiled `FeatureExtraction` binary, or a container image |
| [OpenFace 3.0](https://VCCN-lab.github.io/facet/detectors/openface3.html) | 8 | 98 | Development release | `uv pip install openface-test` |
| [py-feat](https://VCCN-lab.github.io/facet/detectors/pyfeat.html) | 17 | 68 | Stable | Installed with facet; weights download on first use |
| [PyAFAR](https://VCCN-lab.github.io/facet/detectors/pyafar.html) | 12 | 468 | Development release | GPU wheel from the PyAFAR repository |
| [AFAR (MATLAB)](https://VCCN-lab.github.io/facet/detectors/afar_matlab.html) | 12 | -- | Experimental | MATLAB, the AFAR toolbox and the MATLAB Engine API for Python |

The [detector overview](https://VCCN-lab.github.io/facet/detectors/overview.html)
compares their outputs and lists each detector's license.

## Installation

facet needs Python 3.11 or 3.12. Clone the repository and install the
checkout into a virtual environment:

```bash
git clone https://github.com/VCCN-lab/facet.git && cd facet
uv venv
uv pip install -e .
uv run facet --help
```

If you plan to contribute, add the test, lint and documentation tools with
the `dev` and `docs` extras: `uv pip install -e ".[dev,docs]"`. The
[installation guide](https://VCCN-lab.github.io/facet/installation.html) covers
GPU support and the setup of each detector.

### Containers

The repository ships recipes in `containers/`: Dockerfiles for Podman and
Docker, and definition files for Apptainer and Singularity. They build a base
image without detectors, an image with all four detectors, and one image per
detector. No image is published. The
[containers guide](https://VCCN-lab.github.io/facet/containers.html) shows you
how to build and run the images with Podman, Docker or Apptainer and how to
add a detector, and lists the detector licenses.

## Quick start

### Python

Detect the AUs of each frame of a video with py-feat:

```python
from facet.au_detection.detectors import PyFeatDetector

detector = PyFeatDetector()
detector.initialize()

# One AUResult per frame
results = detector.detect_video("expression_video.mp4")
for frame in results[:3]:
    print(frame.frame_id, frame.au_intensity, frame.au_presence)
```

### Command line

Run detection and analysis from the command line:

```bash
# One video, written to a CSV
uv run facet detect video expression_video.mp4 --detector pyfeat --output results.csv

# The publication dataset, then every clip in it
uv run facet dataset download --output ./data/ds-facet
uv run facet detect bids --bids-dir ./data/ds-facet --detector pyfeat

# A directory of videos that is not a BIDS dataset
uv run facet detect directory --input-dir /path/to/videos --detector pyfeat

# Temporal dynamics and landmark displacement over the derivatives
uv run facet analyze temporal --bids-dir ./data/ds-facet --detector pyfeat --aus 6 12
uv run facet analyze displacement --bids-dir ./data/ds-facet --detector openface2 --plot
```

`--detector` takes `openface2`, `openface3`, `pyafar` or `pyfeat`. It defaults
to `openface2`. The displacement analysis reads OpenFace 2.x derivatives. The
[command-line reference](https://VCCN-lab.github.io/facet/cli.html) lists every
subcommand and flag.

## Usage examples

### Temporal dynamics

Find the onsets and offsets of AU 12 in the frames from the quick start, and
cross-correlate AU 6 with AU 12:

```python
from facet.au_detection.temporal import TemporalAUAnalyzer

analyzer = TemporalAUAnalyzer(onset_threshold=0.5)

# Onsets and offsets of AU 12 (lip corner puller)
dynamics = analyzer.compute_onset_offset(results, au_id=12)
print(f"Onsets at frames: {dynamics.onset_frames}")
print(f"Offsets at frames: {dynamics.offset_frames}")

# Cross-correlation between AU 6 (cheek raiser) and AU 12
correlation = analyzer.cross_correlate_aus(results, au1_id=6, au2_id=12, max_lag=10)
print(f"Peak correlation: {correlation.max_correlation} at lag {correlation.optimal_lag}")
```

### AU visualization

Plot AU 6 and AU 12 as a heatmap and as intensities over the frames:

```python
from facet.au_detection.visualization import AUVisualizer

visualizer = AUVisualizer()

# plot_au_heatmap takes one intensity array per AU
activations = {au: analyzer.extract_au_sequence(results, au, use_intensity=True) for au in [6, 12]}
figure = visualizer.plot_au_heatmap(activations)
figure.savefig("heatmap.png")

# plot_au_intensities takes the AUResult frames
figure = visualizer.plot_au_intensities(results, au_list=[6, 12])
figure.savefig("intensities.png")
```

Both methods return a matplotlib `Figure`.

## Development

Install the development tools, then run the tests and the formatting and lint
checks:

```bash
uv pip install -e ".[dev,docs]"

# Tests
uv run pytest tests/ -m "not integration"

# Formatting and linting
uv run black --check facet tests examples
uv run flake8 facet tests examples
uv run codespell
```

[CONTRIBUTING.rst](CONTRIBUTING.rst) describes the development workflow and the
pull request process.

## Documentation

- [Documentation](https://VCCN-lab.github.io/facet)
- [Installation guide](https://VCCN-lab.github.io/facet/installation.html)
- [Usage guide](https://VCCN-lab.github.io/facet/usage.html)
- [Detectors](https://VCCN-lab.github.io/facet/detectors/overview.html)
- [Example gallery](https://VCCN-lab.github.io/facet/auto_examples/index.html)
- [API reference](https://VCCN-lab.github.io/facet/api_ref.html)
- [Command-line reference](https://VCCN-lab.github.io/facet/cli.html)

## Citation

To cite facet, use the preprint:

```bibtex
@article{nizamoglu2026facet,
  title={Benchmarking and Quantifying Facial Motion With Controlled Photorealistic Avatars},
  author={Nizamo{\u{g}}lu, Hilal and Herholz, Peer and Dobs, Katharina},
  year={2026},
  journal={PsyArXiv},
  doi={10.31234/osf.io/jpa6v_v2},
  url={https://doi.org/10.31234/osf.io/jpa6v_v2}
}
```

[CITATION.cff](CITATION.cff) holds the same reference. GitHub's "Cite this
repository" button renders it as BibTeX or APA. Each detector's page in the
documentation gives that detector's reference.

## License

facet's own code is licensed under BSD-3-Clause (see [LICENSE](LICENSE)). The
detectors keep their own licenses. The
[detector overview](https://VCCN-lab.github.io/facet/detectors/overview.html#detector-licenses)
lists them.

## Support

- **Bug reports, feature requests and questions**: [GitHub Issues](https://github.com/VCCN-lab/facet/issues)
