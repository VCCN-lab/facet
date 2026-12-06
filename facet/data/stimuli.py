"""Download the publication stimuli from Zenodo as a BIDS dataset.

The stimuli are deposited on Zenodo, whose public REST API serves published
records without credentials. Every file in a record carries a size and an md5
checksum, and each download is checked against both.

The record holds a BIDS dataset split into one archive per avatar. The archives
are unpacked and the dataset is placed as it is. A record of loose stimuli is
converted to BIDS.
"""

import hashlib
import logging
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

# The Zenodo *concept* record of the publication stimuli. It resolves to the
# latest version of the deposit; each version carries a DOI of its own.
#   concept: 10.5281/zenodo.23536556  ->  latest version
#   v1:      10.5281/zenodo.23536557
ZENODO_RECORD_ID = "23536556"

ZENODO_API_RECORDS = "https://zenodo.org/api/records"

_CHUNK_SIZE = 1 << 20
_TIMEOUT = 60


def _fetch_record(record_id: str) -> Dict:
    """Read a Zenodo record's metadata.

    Parameters
    ----------
    record_id : str
        Numeric Zenodo record id, without the ``10.5281/zenodo.`` prefix.

    Returns
    -------
    dict
        The record as Zenodo's API returns it.

    Raises
    ------
    requests.HTTPError
        If the record does not resolve. Zenodo reserves a DOI when a deposit
        is created and mints it when the deposit is published, so an
        unpublished draft answers 404.
    """
    response = requests.get(f"{ZENODO_API_RECORDS}/{record_id}", timeout=_TIMEOUT)
    response.raise_for_status()
    return response.json()


def _record_files(record: Dict) -> List[Dict]:
    """Reduce a record's file list to what a download needs.

    Parameters
    ----------
    record : dict
        A record as returned by :func:`_fetch_record`.

    Returns
    -------
    list of dict
        One entry per file, with ``key``, ``size``, ``md5`` and ``url``. The
        checksum arrives as ``"md5:<hex>"`` and is returned as the hex digest.

    Raises
    ------
    ValueError
        If the record lists no file, or a file carries no checksum to verify
        its download against.
    """
    files = record.get("files")
    if not files:
        raise ValueError(f"Zenodo record {record.get('id')} lists no files, so there is nothing to download.")
    return [_record_entry(item) for item in files]


def _record_entry(item: Dict) -> Dict:
    """Reduce one file of a record to its key, size, md5 digest and URL.

    Parameters
    ----------
    item : dict
        One element of a record's ``files`` list.

    Returns
    -------
    dict
        ``key``, ``size``, ``md5`` (the hex digest) and ``url``.

    Raises
    ------
    ValueError
        If the file carries no checksum, or an empty one.
    """
    checksum = item.get("checksum")
    if not checksum:
        raise ValueError(f"{item['key']!r} carries no checksum, so its download cannot be verified.")
    return {
        "key": item["key"],
        "size": item["size"],
        "md5": checksum.split(":", 1)[1] if ":" in checksum else checksum,
        "url": item["links"]["self"],
    }


def _assert_no_name_collisions(entries: List[Dict]) -> None:
    """Raise if two record entries would be written to the same filename.

    A Zenodo key may contain slashes, so two distinct keys can reduce to one
    basename, and the second download would overwrite the first.

    Parameters
    ----------
    entries : list of dict
        File entries from :func:`_record_files`.

    Raises
    ------
    ValueError
        If any filename is claimed by more than one entry.
    """
    seen: Dict[str, str] = {}
    for entry in entries:
        name = Path(entry["key"]).name
        if name in seen:
            raise ValueError(
                f"Record entries {seen[name]!r} and {entry['key']!r} both download to "
                f"{name!r}; their filenames collide."
            )
        seen[name] = entry["key"]


def _download_file(url: str, destination: Path) -> str:
    """Stream one file to disk, returning its md5 hex digest.

    Parameters
    ----------
    url : str
        Direct content URL from the record's file entry.
    destination : Path
        File to write.

    Returns
    -------
    str
        md5 hex digest of the bytes written.
    """
    digest = hashlib.md5()
    with requests.get(url, stream=True, timeout=_TIMEOUT) as response:
        response.raise_for_status()
        with open(destination, "wb") as handle:
            for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
                if not chunk:
                    continue
                digest.update(chunk)
                handle.write(chunk)
    return digest.hexdigest()


def _verify(destination: Path, entry: Dict, digest: str) -> None:
    """Check a downloaded file against the size and checksum Zenodo reports.

    Parameters
    ----------
    destination : Path
        The file that was written.
    entry : dict
        The record entry it was written from.
    digest : str
        md5 hex digest computed while writing.

    Raises
    ------
    ValueError
        If the size or the checksum differs from the record. The file is
        deleted first.
    """
    written = destination.stat().st_size
    if written != entry["size"]:
        destination.unlink()
        raise ValueError(
            f"{entry['key']!r} downloaded with size {written}, but the record "
            f"reports {entry['size']}; the transfer was truncated."
        )
    if digest != entry["md5"]:
        destination.unlink()
        raise ValueError(
            f"{entry['key']!r} failed its checksum: md5 {digest}, but the "
            f"record reports {entry['md5']}; the download is corrupt."
        )


def download_record(record_id: str, save_dir: Path) -> int:
    """Download every file of a Zenodo record into a directory.

    Parameters
    ----------
    record_id : str
        Numeric Zenodo record id.
    save_dir : Path
        Directory to write into. Created if absent.

    Returns
    -------
    int
        Number of files downloaded.

    Raises
    ------
    ValueError
        If the record lists no file, a file carries no checksum, two entries
        collide on a filename, or a file fails its size or checksum check.
    requests.HTTPError
        If the record or any file cannot be fetched.
    """
    entries = _record_files(_fetch_record(record_id))
    _assert_no_name_collisions(entries)
    _download_entries(entries, save_dir)

    logger.info(f"Downloaded {len(entries)} files from Zenodo record {record_id}")
    return len(entries)


def _download_entries(entries: List[Dict], save_dir: Path) -> None:
    """Download and verify record entries into a directory.

    Parameters
    ----------
    entries : list of dict
        File entries from :func:`_record_files`.
    save_dir : Path
        Directory to write into. Created if absent.

    Raises
    ------
    ValueError
        If a file fails its size or checksum check.
    requests.HTTPError
        If any file cannot be fetched.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    for entry in entries:
        destination = save_dir / Path(entry["key"]).name
        logger.info(f"Downloading {entry['key']} ({entry['size']} bytes)")
        digest = _download_file(entry["url"], destination)
        _verify(destination, entry, digest)


def _record_is_bids(entries: List[Dict]) -> bool:
    """Report whether a record carries a top-level BIDS dataset description.

    Parameters
    ----------
    entries : list of dict
        File entries from :func:`_record_files`.

    Returns
    -------
    bool
        True if one entry downloads as ``dataset_description.json``.
    """
    return any(Path(entry["key"]).name == "dataset_description.json" for entry in entries)


def _assert_empty(directory: Path, reason: str) -> None:
    """Raise if a directory exists and already holds files.

    Parameters
    ----------
    directory : Path
        Directory to check. An absent directory passes.
    reason : str
        Why the directory must be empty, appended to the error message.

    Raises
    ------
    ValueError
        If ``directory`` holds any entry.
    """
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(
            f"{directory} already contains files, and {reason}. Use an empty or non-existent directory."
        )


def _extract_archives(save_dir: Path) -> int:
    """Unpack and remove any zip archives in a directory.

    Parameters
    ----------
    save_dir : Path
        Directory to unpack in place.

    Returns
    -------
    int
        Number of archives unpacked.

    Raises
    ------
    ValueError
        If an archive member would be written outside ``save_dir``.
    """
    save_dir = Path(save_dir)
    archives = sorted(save_dir.glob("*.zip"))

    for archive in archives:
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.namelist():
                target = (save_dir / member).resolve()
                if not target.is_relative_to(save_dir.resolve()):
                    raise ValueError(
                        f"{archive.name!r} contains {member!r}, which would be written outside {save_dir}."
                    )
            bundle.extractall(save_dir)
        logger.info(f"Extracted {archive.name}")
        archive.unlink()

    return len(archives)


def _cleanup_raw_dir(save_dir: Path) -> None:
    """Remove the intermediate download directory and its contents.

    Parameters
    ----------
    save_dir : Path
        Directory to delete. Ignored if absent.
    """
    save_dir = Path(save_dir)
    if save_dir.exists():
        num_files = len(list(save_dir.glob("*")))
        shutil.rmtree(save_dir)
        logger.info(f"Deleted {num_files} intermediate files from: {save_dir}")


def _place_dataset(save_dir: Path, bids_dir: Path) -> Path:
    """Move an already-BIDS download to its destination.

    Parameters
    ----------
    save_dir : Path
        Directory holding the unpacked dataset.
    bids_dir : Path
        Where the dataset should end up.

    Returns
    -------
    Path
        ``bids_dir``, holding the dataset.

    Raises
    ------
    ValueError
        If ``bids_dir`` already holds files. The record carries its own
        ``participants.tsv`` and ``dataset_description.json``.
    """
    save_dir, bids_dir = Path(save_dir), Path(bids_dir)
    if save_dir.resolve() == bids_dir.resolve():
        return bids_dir

    if bids_dir.exists() and any(bids_dir.iterdir()):
        raise ValueError(
            f"{bids_dir} already contains files, and the downloaded record is a "
            f"complete BIDS dataset with its own participants.tsv and "
            f"dataset_description.json. Use an empty or non-existent directory."
        )

    bids_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(save_dir), str(bids_dir))
    logger.info(f"BIDS dataset placed at: {bids_dir}")
    return bids_dir


def download_publication_stimuli(
    save_dir: Optional[Path] = None,
    convert_to_bids: bool = True,
    bids_root: Optional[Path] = None,
    record_id: str = ZENODO_RECORD_ID,
) -> Path:
    """Download the publication stimuli and optionally convert them to BIDS.

    Parameters
    ----------
    save_dir : Path or None, optional
        Directory for the raw download. Defaults to
        ``./data/publication_stimuli``. Must be empty or absent, since every
        archive in it is unpacked and removed.
    convert_to_bids : bool, optional
        Convert the download into a BIDS dataset and remove the raw copy.
        Default is True.
    bids_root : Path or None, optional
        BIDS output directory. Defaults to ``./data/ds-facet``. A record that
        is already a BIDS dataset is placed here as-is, so the directory must
        be empty or absent. A record of loose stimuli is converted into it,
        adding to an existing BIDS dataset.
    record_id : str, optional
        Zenodo record to download. Defaults to the publication record.

    Returns
    -------
    Path
        The BIDS dataset when ``convert_to_bids`` is True, otherwise the
        directory holding the raw download.

    Raises
    ------
    requests.HTTPError
        If the record does not resolve, as for an unpublished Zenodo
        deposit.
    ValueError
        If ``save_dir`` already holds files, if the record is a BIDS dataset
        and ``bids_root`` already holds files, if the record lists no file or
        a file without a checksum, or if a download fails its size or checksum
        check. Both directory checks run before any file is downloaded.
    """
    save_dir = Path(save_dir) if save_dir is not None else Path("./data/publication_stimuli")
    bids_dir = Path(bids_root) if bids_root is not None else Path("./data/ds-facet")
    _assert_empty(save_dir, "every archive in the download directory is unpacked and removed")

    logger.info("facet publication stimuli")
    logger.info(f"Zenodo record: https://doi.org/10.5281/zenodo.{record_id}")
    logger.info(f"Save directory: {save_dir.absolute()}")

    entries = _record_files(_fetch_record(record_id))
    _assert_no_name_collisions(entries)
    if convert_to_bids and _record_is_bids(entries) and save_dir.resolve() != bids_dir.resolve():
        _assert_empty(bids_dir, "the record is a complete BIDS dataset with its own metadata")
    _download_entries(entries, save_dir)
    _extract_archives(save_dir)

    if not convert_to_bids:
        return save_dir

    from .bids_converter import convert_to_bids as do_bids_conversion
    from .bids_converter import is_bids_directory

    # A deposit split into one archive per avatar unpacks into a BIDS dataset,
    # which is placed without conversion.
    if is_bids_directory(save_dir):
        logger.info("The record already holds a BIDS dataset; placing it as-is")
        return _place_dataset(save_dir, bids_dir)

    logger.info("Converting to BIDS format...")
    bids_output = do_bids_conversion(
        source_dir=save_dir,
        bids_root=bids_dir,
        session=None,
        dataset_name="FACET Publication Stimuli",
    )
    logger.info(f"BIDS dataset created at: {bids_output}")

    logger.info("Cleaning up intermediate files...")
    _cleanup_raw_dir(save_dir)
    return bids_output
