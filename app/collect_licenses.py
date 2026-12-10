#!/usr/bin/env python3
# =============================================================================
# AutoBIDSify - Automated BIDS Standardization with an LLM-First Framework
#
# Authors:   Yiyi Liu <liu.yiyi3 at northeastern.edu>
#            Qianqian Fang <q.fang at neu.edu>
# Copyright: Yiyi Liu, Qianqian Fang, 2025-2026
# License:   MIT, see LICENSE for details
# Website:   https://neurojson.org/Page/autobidsify
#
# Reference:
#   Y. Liu and Q. Fang, "Auto-BIDSify: An LLM-First Automated Neuroimaging Data
#   Standardization Framework," Optica Biophotonics Congress 2026, paper BW2A.1.
#   https://doi.org/10.1364/BRAIN.2026.BW2A.1
# =============================================================================
"""Add license notices to a PyInstaller bundle of the desktop app.

Run after `pyinstaller build.spec`, from app/full or app/execval:

    python ../collect_licenses.py dist/<BundleName>

It writes two files into the bundle folder:

* LICENSE.txt: AutoBIDSify's own MIT license.
* THIRD_PARTY_LICENSES.txt: the license of the Python interpreter and the
  license files of every Python package installed in the build environment.

The bundle redistributes these components in binary form, and their licenses
(MIT, BSD, Apache-2.0, PSF and others) require their notices to ship with it.
"""

import platform
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LICENSE_PREFIXES = ("LICENSE", "LICENCE", "COPYING", "NOTICE", "AUTHORS")
SKIP = {"autobidsify", "pip"}  # autobidsify goes in LICENSE.txt; pip is never bundled
RULE = "=" * 79


def read(path):
    return path.read_text(encoding="utf-8", errors="replace").strip()


def python_license():
    for path in (Path(sysconfig.get_paths()["stdlib"]) / "LICENSE.txt",
                 Path(sys.base_prefix) / "LICENSE.txt"):
        if path.is_file():
            return read(path)
    return None


def license_files(dist):
    """License files in the package's .dist-info/.egg-info folder: everything
    under its licenses/ subfolder (PEP 639), plus LICENSE*/COPYING*/NOTICE*/
    AUTHORS* files at any depth."""
    found = []
    for f in dist.files or []:
        parts = f.parts
        meta = next((i for i, p in enumerate(parts) if p.endswith((".dist-info", ".egg-info"))), None)
        if meta is None:
            continue
        rest = parts[meta + 1:]
        in_licenses_dir = len(rest) > 1 and rest[0] == "licenses"
        if in_licenses_dir or f.name.upper().startswith(LICENSE_PREFIXES):
            path = Path(dist.locate_file(f))
            if path.is_file():
                found.append(("/".join(rest), read(path)))
    return found


def declared_license(meta):
    expr = meta.get("License-Expression")
    if expr:
        return expr
    text = (meta.get("License") or "").strip()
    if text and "\n" not in text and len(text) < 100:
        return text
    classifiers = [c.split("::")[-1].strip()
                   for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
    return ", ".join(classifiers) or "not declared"


def project_url(meta):
    if meta.get("Home-page"):
        return meta["Home-page"]
    for entry in meta.get_all("Project-URL") or []:
        return entry.split(",", 1)[-1].strip()
    return "unknown"


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python collect_licenses.py <bundle_dir>")
    bundle = Path(sys.argv[1])
    if not bundle.is_dir():
        sys.exit(f"Bundle folder not found: {bundle}")

    (bundle / "LICENSE.txt").write_text(read(REPO_ROOT / "LICENSE") + "\n", encoding="utf-8")

    out = [
        "AutoBIDSify desktop application: third-party licenses",
        RULE,
        "",
        "This application bundles the Python interpreter and the Python packages",
        "listed below. Each is distributed under its own license, reproduced here",
        "as shipped with the component. AutoBIDSify itself is released under the",
        "MIT License; see LICENSE.txt.",
        "",
    ]

    py_text = python_license()
    out += [RULE, f"Python {platform.python_version()}", "License: PSF-2.0", RULE, "",
            py_text or "See https://docs.python.org/3/license.html", ""]

    dists = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name and name.lower() not in SKIP:
            dists.setdefault(name.lower(), dist)

    missing = []
    for key in sorted(dists):
        dist = dists[key]
        meta = dist.metadata
        out += [RULE, f"{meta['Name']} {dist.version}",
                f"License: {declared_license(meta)}",
                f"Project: {project_url(meta)}", RULE, ""]
        files = license_files(dist)
        if not files:
            missing.append(meta["Name"])
            out += ["(No license file is shipped in this package's metadata.)", ""]
        for fname, text in files:
            out += [f"--- {fname} ---", "", text, ""]

    (bundle / "THIRD_PARTY_LICENSES.txt").write_text("\n".join(out), encoding="utf-8")

    print(f"Wrote LICENSE.txt and THIRD_PARTY_LICENSES.txt ({len(dists)} packages) to {bundle}")
    if py_text is None:
        print("WARNING: Python's LICENSE.txt not found; wrote a link instead.")
    if missing:
        print("WARNING: no license file shipped for: " + ", ".join(missing))


if __name__ == "__main__":
    main()
