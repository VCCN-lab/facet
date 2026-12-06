## What this changes

<!-- What the change does, and why. Link any issue it closes. -->

## Checklist

- [ ] Tests were written first, and fail without the change
- [ ] `uv run pytest` passes
- [ ] `uv run flake8 facet tests examples` passes
- [ ] `uv run black --check facet tests examples` passes
- [ ] `uv run codespell` passes
- [ ] `uv run make -C docs clean html` builds (warnings fail the build)
- [ ] New public functions have a numpydoc docstring and an entry in `docs/source/api_ref.rst`
- [ ] `CHANGES.rst` has an entry for the change
- [ ] Every code example in the changed documentation was run

## Notes for the reviewer

<!-- Anything surprising: a decision taken, a trade-off, something left out. -->
