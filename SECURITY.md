# Security policy

This page shows you how to report a vulnerability in facet and what this
policy covers.

## Supported versions

facet is at `0.1.0`. Fixes are made against `main`.

## Reporting a vulnerability

Report a vulnerability privately through GitHub. The **Security** tab of this
repository has a **Report a vulnerability** button. Only the maintainers can
see the reports you send there.

In your report, name what was running (facet version, Python version,
operating system and detector), what you observed, and how to reproduce it.

## Scope

facet runs third-party detectors (OpenFace 2.x, OpenFace 3.0, PyAFAR and
py-feat) and reads model weights those projects distribute. Report a
vulnerability in one of them to that project. facet takes up the fix once it is
available.
This policy covers facet's own code: the CLI, the detector classes, the BIDS
conversion, the file readers and writers, and the container recipes.

facet processes face recordings, and facet's outputs can identify the people
recorded. If you run facet, you are responsible for handling that data. facet
writes its outputs into a dataset's `derivatives/` directory or to the path
given with `--output`. It sends no data to remote services. It downloads only
the publication stimuli and detector model weights.
