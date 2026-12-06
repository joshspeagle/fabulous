# The identity's colors and fill opacity: the one source that fab.plot and
# docs/_scripts/brand.py read (DECISIONS #37). brand.md records the choice.

THEMES = {
    "light": {
        "background": "#FBFAF7",
        "ink": "#1C1E24",
        "muted": "#5B606B",
        "code": "#EFECE4",
        "nominal": "#3D424C",
        "bayes": "#D80F65",
        "frequentist": "#583BF5",
        "alert": "#E27316",
        "other": "#519F4E",
    },
    "dark": {
        "background": "#15171C",
        "ink": "#ECEAE4",
        "muted": "#A3A8B3",
        "code": "#23262D",
        "nominal": "#C9CDD4",
        "bayes": "#FA8EA8",
        "frequentist": "#AAAEFD",
        "alert": "#FE613E",
        "other": "#3CA340",
    },
}
# the opacity of a region over the background; a solid line of its color outlines it
FILL = 0.3
