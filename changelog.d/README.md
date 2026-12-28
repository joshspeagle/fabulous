# Changelog fragments

A pull request with a user-visible change adds `<issue>.<type>.md` here, one entry without
its bullet or issue number. The types are `added`, `changed`, `deprecated`, `removed` and
`fixed`, and a second entry of one type is `<issue>.<type>.2.md`. At a release,
`towncrier build --yes --version <version>` writes the entries into `CHANGELOG.md` and
deletes them.
