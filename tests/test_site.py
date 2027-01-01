"""The deployed site: the newest release at the root, main in dev/, and the pages' descriptions."""

import pathlib
import re
import runpy

import pytest

DOCS = pathlib.Path(__file__).parents[1] / "docs"
VERSIONS = runpy.run_path(str(DOCS / "_scripts/versions.py"))
SITE, HEADER, STYLES = VERSIONS["SITE"], VERSIONS["HEADER"], VERSIONS["STYLES"]
THEME = "_static/fabulous.css"


def page(title):
    return (
        f'<html><head><title>{title}</title><link rel="stylesheet" href="{THEME}"></head><body>'
        f'<a href="#main">Skip</a>{HEADER}</header><main id="main">{title}</main></body></html>'
    )


def write_site(folder, version, titles, files):
    files = files | {name: page(title) for name, title in titles.items()}
    files["_static/documentation_options.js"] = f"const OPTIONS = {{ VERSION: '{version}' }};"
    # not a page
    files["_static/plain.html"] = ""
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, "utf-8")
    return folder


@pytest.fixture
def sites(tmp_path):
    titles = {
        "index.html": "released home",
        "guide/old.html": "released guide",
        "gone.html": "gone",
    }
    release = write_site(tmp_path / "release", "1.0.0", titles, {})
    titles = {
        "index.html": "new home",
        "guide/old.html": "changed guide",
        "guide/new.html": "new guide",
        "404.html": "not found",
    }
    files = {
        STYLES: ".fab-versions {}",
        "badges/coverage.json": "{}",
        "llms.txt": f"- [New]({SITE}guide/new.html): a guide\n",
    }
    return release, write_site(tmp_path / "main", "1.1.0.dev0", titles, files), tmp_path / "out"


def links(text):
    return re.findall(r'<a href="([^"#]*)">', text)


def test_the_release_keeps_its_addresses_and_main_is_in_dev(sites):
    release, main, out = sites
    VERSIONS["join"](release, main, "1.0.0", out)
    assert "released guide" in (out / "guide/old.html").read_text("utf-8")
    assert "changed guide" in (out / "dev/guide/old.html").read_text("utf-8")
    assert not (out / "guide/new.html").exists()
    # the README's badge, and the styles of the bar on the pages of a release without them
    assert (out / "badges/coverage.json").exists()
    assert (out / STYLES).exists()
    assert f"]({SITE}dev/guide/new.html)" in (out / "dev/llms.txt").read_text("utf-8")


def test_each_page_links_the_same_page_of_the_other_version_where_it_exists(sites):
    release, main, out = sites
    VERSIONS["join"](release, main, "1.0.0", out)
    texts = {
        name: (out / name).read_text("utf-8")
        for name in ["guide/old.html", "gone.html", "dev/guide/old.html", "dev/guide/new.html"]
    }
    assert links(texts["guide/old.html"]) == ["../dev/guide/old.html"]
    assert links(texts["gone.html"]) == ["dev/index.html"]
    assert links(texts["dev/guide/old.html"]) == ["../../guide/old.html"]
    assert links(texts["dev/guide/new.html"]) == ["../../index.html"]
    assert {name for name, text in texts.items() if "the development version" in text} == {
        "dev/guide/old.html",
        "dev/guide/new.html",
    }
    canonical = {
        name: re.findall('rel="canonical" href="(.*?)"', text) for name, text in texts.items()
    }
    assert canonical == {
        "guide/old.html": [f"{SITE}guide/old.html"],
        "gone.html": [f"{SITE}gone.html"],
        "dev/guide/old.html": [f"{SITE}guide/old.html"],
        "dev/guide/new.html": [f"{SITE}dev/guide/new.html"],
    }


def test_the_page_of_a_missing_address_resolves_its_links_from_the_root(sites):
    # GitHub Pages shows it at any depth
    release, main, out = sites
    VERSIONS["join"](release, main, "1.0.0", out)
    text = (out / "404.html").read_text("utf-8")
    assert text.index(f'<base href="{SITE}">') < text.index("href=", text.index("<title>"))
    assert 'href="404.html#main"' in text
    assert links(text) == ["dev/index.html"]
    # a page of main, whose theme can differ from that of the release
    assert f'href="dev/{THEME}"' in text
    assert f'href="{THEME}"' in (out / "index.html").read_text("utf-8")
    assert not (out / "dev/404.html").exists()


def test_a_wrong_empty_or_foreign_release_site_is_never_joined(sites):
    release, main, out = sites
    with pytest.raises(SystemExit, match=r"is the site of 1\.0\.0, and pip installs 1\.0\.1"):
        VERSIONS["join"](release, main, "1.0.1", out)
    (out.parent / "empty").mkdir()
    with pytest.raises(SystemExit, match="holds no built site"):
        VERSIONS["join"](out.parent / "empty", main, "1.0.0", out)
    assert not out.exists()
    (release / "gone.html").write_text("<html><head></head><body></body></html>", "utf-8")
    with pytest.raises(SystemExit, match=r"gone\.html does not have the header"):
        VERSIONS["join"](release, main, "1.0.0", out)


def test_the_theme_has_what_the_bar_of_versions_needs():
    theme = DOCS / "_themes/fabulous"
    assert (theme / "layout.html").read_text("utf-8").count(HEADER) == 1
    assert (theme / "static" / pathlib.Path(STYLES).name).exists()


def test_every_page_has_a_description_of_its_own_that_a_search_result_shows_whole():
    paths = [path for path in DOCS.rglob("*.md") if path.relative_to(DOCS).parts[0] != "design"]
    found = {}
    for path in paths:
        front = re.match(r"---\n(.*?)\n---\n", path.read_text("utf-8"), re.S)
        tag = r"^myst:\n  html_meta:\n    description: (.+)$"
        description = front and re.search(tag, front[1], re.M)
        found[path.relative_to(DOCS).as_posix()] = description[1].strip('"') if description else ""
    assert found
    # search engines cut a longer one
    assert {name: text for name, text in found.items() if not 0 < len(text) <= 155} == {}
    assert len(set(found.values())) == len(found)
