"""Rewrite paths under the building account in the generated gallery pages.

The executed examples print commands and warnings that name files under the
account that ran them. Each root under that account's ``/home``, ``/data``,
``/raid`` or ``/scratch`` directory is replaced with ``/path/to/``, keeping the
rest of the path. The random suffix of each ``tempfile`` workspace under
``/tmp`` is replaced with ``XXXXXXXX``.
"""

import re
from pathlib import Path
from typing import List

PLACEHOLDER = "/path/to/"
BASES = ("home", "data", "raid", "scratch")
SUFFIXES = (".rst", ".py", ".ipynb")
# tempfile.mkdtemp(prefix="facet-...-") appends eight characters.
_WORKSPACE = re.compile(r"(/tmp/[\w.-]+-)[a-z0-9_]{8}(?![\w.-])")


def scrub(text: str, user: str) -> str:
    """Replace the user's roots in ``text`` with the placeholder.

    Parameters
    ----------
    text : str
        Page content.
    user : str
        Account name whose ``/home``, ``/data``, ``/raid`` and ``/scratch``
        directories are replaced.

    Returns
    -------
    str
        ``text`` with every ``/<base>/<user>/`` replaced by ``/path/to/`` and
        every workspace suffix replaced by ``XXXXXXXX``.
    """
    for base in BASES:
        text = text.replace(f"/{base}/{user}/", PLACEHOLDER)
    return _WORKSPACE.sub(r"\1XXXXXXXX", text)


def scrub_gallery(gallery_dir: Path, user: str) -> List[Path]:
    """Rewrite every gallery page, script and notebook that :func:`scrub` changes.

    Parameters
    ----------
    gallery_dir : Path
        Directory holding the generated pages, searched recursively.
    user : str
        Account name, as for :func:`scrub`.

    Returns
    -------
    list of Path
        The pages that were rewritten, sorted.
    """
    changed = []
    pages = (page for page in Path(gallery_dir).rglob("*") if page.suffix in SUFFIXES)
    for page in sorted(pages):
        # Decoding the raw bytes keeps the carriage returns progress bars
        # write; text mode would translate them into line breaks.
        text = page.read_bytes().decode("utf-8")
        cleaned = scrub(text, user)
        if cleaned != text:
            page.write_bytes(cleaned.encode("utf-8"))
            changed.append(page)
    return changed
