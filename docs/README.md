# Documentation build

This page shows you how to build the facet documentation and its example
gallery.

## Prerequisites

Install the documentation tools into the virtual environment with the `docs`
extra:

```bash
uv pip install -e ".[docs]"
```

## Build commands

To build the documentation from scratch, run:

```bash
# Clean build, from the repository root
uv run make -C docs clean html
```

The build writes `docs/build/html/index.html`. Open it in a browser.

## Example gallery

`docs/source/auto_examples/` is committed. A build re-executes an example only
when its source differs from the `.md5` stamp beside it. A clean build with an
unchanged gallery executes nothing. If you delete `source/auto_examples`, the
build re-executes every example. That needs the publication dataset, the
detector containers and a GPU. "Example gallery" in `CONTRIBUTING.rst`
describes when the gallery is regenerated.

The examples read the publication stimuli from `examples/data/ds-facet`.
Download them there with:

```bash
uv run facet dataset download --output examples/data/ds-facet
```

The command fetches the 70 clips of the Zenodo record (about 210 MB once
unpacked). The record is a BIDS dataset, and the command puts it in place as
it is. You need no credentials.

## Troubleshooting

The error "Documentation options could not be found in index" comes from a
Sphinx version below 5.0. To install a supported version, run
`uv pip install -e ".[docs]"`.
