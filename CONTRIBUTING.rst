============
Contributing
============

This guide shows you how to set up facet for development, which checks your
change has to pass, and how to open a pull request.

Report bugs and request features in the
`GitHub issues <https://github.com/VCCN-lab/facet/issues>`_. In a bug report,
name the facet version, the Python version, the operating system and the
detector, and the steps that reproduce the bug. Issues labeled ``bug`` and
``enhancement`` are open to anyone who wants to work on them.

Setup
-----

1. Fork the ``facet`` repository on GitHub and clone your fork::

    $ git clone git@github.com:<username>/facet.git
    $ cd facet

2. Install the checkout into a virtual environment, with the test, lint and
   documentation tools::

    $ uv venv
    $ source .venv/bin/activate   # On Windows: .venv\Scripts\activate
    $ uv pip install -e ".[dev,docs]"

3. Create a branch for your change::

    $ git checkout -b name-of-the-change

Development workflow
--------------------

- Write the tests first. Commit a test that fails without your change before
  the code that passes it. Change a test only when the requirement changes.
- Write tests with pytest, as functions, with fixtures for objects that persist
  between tests.
- Follow PEP 8 in the package, the tests and the examples. flake8 checks it, and
  black formats the code.
- Raise errors. Issue a warning where a caller can carry on.
- Keep ``__init__.py`` files free of code and imports.
- Give every module, class and function a numpydoc docstring.

Tests
-----

Run the checks CI runs, over the paths CI lints::

    $ uv run flake8 facet tests examples
    $ uv run black --check facet tests examples
    $ uv run codespell
    $ uv run pytest tests/ -m "not integration"

To apply the formatting, run ``black`` without ``--check``. ``codespell``
takes its scope from ``pyproject.toml``. The integration tests download the
publication stimuli from Zenodo. Run them with::

    $ uv run pytest tests/ -m integration

Documentation
-------------

The documentation build fails on any warning. Build the documentation
with::

    $ uv run make -C docs clean html

Open the result in ``docs/build/html/index.html``. Give a new public function a
numpydoc docstring and an entry in ``docs/source/api_ref.rst``. Document a new
command-line flag in ``docs/source/cli.rst``.

Pull requests
-------------

Your pull request needs to:

1. include tests for the change;
2. update the documentation when it adds or changes functionality;
3. add an entry to ``CHANGES.rst``;
4. pass the checks above on CPython 3.11 and 3.12, the range
   ``requires-python`` declares.

Push the branch to your fork and open the pull request on GitHub. The pull
request template lists the checks.

Example gallery
---------------

The example gallery in ``docs/source/auto_examples/`` is run locally and
committed. A documentation build re-runs an example only when its source differs
from the ``.md5`` stamp beside it. The stamp covers the example source alone. A
change to facet's own code leaves each page as it was last run.

If your change alters what a detector writes, regenerate the affected pages on a
machine with the publication dataset and that detector's image. Commit them
with the change. The examples read the dataset from ``examples/data/ds-facet``.
Download it there with::

    $ uv run facet dataset download --output examples/data/ds-facet
