"""Helpers for filenames and relative paths stored in PyMIC manifests."""

import ntpath
import os


def portable_basename(path):
    """Return the final component, accepting both slash styles."""
    return ntpath.basename(os.fspath(path))


def directory_name(path):
    """Return the last directory component, ignoring trailing separators."""
    return ntpath.basename(ntpath.normpath(os.fspath(path)))


def flatten_path(path):
    """Replace directory separators when creating a single output filename."""
    path = os.fspath(path)
    drive, _ = ntpath.splitdrive(path)
    if drive:
        path = path.replace(":", "_", 1)
    return path.replace("/", "_").replace("\\", "_")


def manifest_path(root, name):
    """Join a manifest filename to its root using native separators."""
    name = os.fspath(name).replace("\\", os.sep).replace("/", os.sep)
    return os.path.join(os.fspath(root), name)


def output_path(root, name):
    """Keep relative manifest directories, using only the name for absolute paths."""
    name = os.fspath(name)
    if ntpath.isabs(name) or ntpath.splitdrive(name)[0]:
        name = portable_basename(name)
    return manifest_path(root, name)


def split_image_extension(path):
    """Split a filename while treating .nii.gz as a single extension."""
    path = os.fspath(path)
    if path.lower().endswith(".nii.gz"):
        return path[:-7], path[-7:]
    return os.path.splitext(path)
