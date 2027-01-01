"""Joins the sites of the newest release and of `main` into the one that is deployed (#246).

The release is at the root, where its pages have always been, and `main` is in `dev/`. The two
folders are the outputs of `sphinx-build` at the release's tag and at `main`. Every page gets a
bar that links the two versions, with a notice on the pages of `main`, and names the page of
the release as the canonical one. Both are added here and not by the theme, since a build does
not know the other version, and the pages of a release are not built again. A release site that
is empty, of another version than VERSION, or without the theme's header is an error, so that it
is never deployed.

    python docs/_scripts/versions.py RELEASE_SITE DEV_SITE VERSION OUT
"""

import html
import pathlib
import posixpath
import re
import shutil
import sys

SITE = "https://joshspeagle.com/fabulous/"
DEV = "dev/"
# the styles of the bar, from the theme of `main` for both versions
STYLES = "_static/versions.css"
# the first element of a page after the link that skips to its content, in the theme's layout.html
HEADER = '<header class="fab-header">'


def pages(site):
    found = {path.relative_to(site).as_posix() for path in site.rglob("*.html")}
    return {page for page in found if not page.startswith("_static/")}


def built_version(site):
    options = site / "_static/documentation_options.js"
    if not (site / "index.html").exists() or not options.exists():
        raise SystemExit(f"{site} holds no built site")
    return re.search(r"VERSION: '(.*?)'", options.read_text("utf-8"))[1]


def bar(page, folder, versions, shared):
    # relative links, so that the site also works from a local folder
    def link(target, text):
        address = posixpath.relpath(target, posixpath.dirname(folder + page) or ".")
        return f'<a href="{address}">{text}</a>'

    release, dev = map(html.escape, versions)
    names = {"": f"{release} (release)", DEV: f"{dev} (development)"}
    # a page that the other version lacks links to its first page
    other = page if shared else "index.html"
    entries = " ".join(
        f'<strong aria-current="true">{name}</strong>' if at == folder else link(at + other, name)
        for at, name in names.items()
    )
    unreleased, notice = "", ""
    if folder == DEV:
        unreleased = " fab-unreleased"
        absent = "" if shared else f" The documentation of {release} does not have this page."
        notice = f"<p>This page describes the development version.{absent}</p>"
    nav = f'<nav aria-label="Version of the documentation">{entries}</nav>'
    return f'<div class="fab-versions{unreleased}">{nav}{notice}</div>\n  '


def add_versions(out, page, folder, versions, shared):
    path = out / folder / page
    text = path.read_text("utf-8")
    if text.count(HEADER) != 1 or text.count("</head>") != 1:
        raise SystemExit(f"{folder}{page} does not have the header of the theme")
    canonical = SITE + ("" if shared else folder) + page.removesuffix("index.html")
    styles = posixpath.relpath(STYLES, posixpath.dirname(page) or ".")
    links = f'<link rel="canonical" href="{canonical}">\n  <link rel="stylesheet" href="{styles}">'
    text = text.replace("</head>", f"{links}\n  </head>")
    text = text.replace(HEADER, bar(page, folder, versions, shared) + HEADER)
    path.write_text(text, "utf-8")


def join(release_site, dev_site, version, out):
    release_site, dev_site, out = map(pathlib.Path, (release_site, dev_site, out))
    versions = built_version(release_site), built_version(dev_site)
    if versions[0] != version:
        raise SystemExit(f"{release_site} is the site of {versions[0]}, and pip installs {version}")
    shutil.copytree(release_site, out)
    shutil.copytree(dev_site, out / DEV)
    shutil.copy(out / DEV / STYLES, out / STYLES)
    # the README's badge has its address at the root
    if (out / DEV / "badges").exists():
        shutil.move(out / DEV / "badges", out / "badges")
    # GitHub Pages shows the 404.html of the root for every missing address, at any depth
    not_found = (out / DEV / "404.html").read_text("utf-8")
    (out / DEV / "404.html").unlink()
    # its layout needs the styles of main
    not_found = re.sub('(href|src)="_static/', rf'\1="{DEV}_static/', not_found)
    not_found = not_found.replace("<head>", f'<head>\n    <base href="{SITE}">', 1)
    not_found = not_found.replace('href="#', 'href="404.html#')
    (out / "404.html").write_text(not_found, "utf-8")

    released, development = pages(release_site) | {"404.html"}, pages(out / DEV)
    for page in released:
        add_versions(out, page, "", versions, page in development)
    for page in development:
        add_versions(out, page, DEV, versions, page in released)
    llms = out / DEV / "llms.txt"
    llms.write_text(llms.read_text("utf-8").replace(f"]({SITE}", f"]({SITE}{DEV}"), "utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    join(*sys.argv[1:])
