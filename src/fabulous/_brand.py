# The identity's colors, opacity and fonts: the one source that fab.plot and
# docs/_scripts/brand.py read (DECISIONS #37). brand.md records the choice.

THEMES = {
    "light": {
        "background": "#FBFAF7",
        "ink": "#1C1E24",
        "muted": "#5B606B",
        "code": "#EFECE4",
        "nominal": "#3D424C",
        "bayes": "#4B48C6",
        "frequentist": "#A85800",
        "alert": "#8C1C13",
    },
    "dark": {
        "background": "#15171C",
        "ink": "#ECEAE4",
        "muted": "#A3A8B3",
        "code": "#23262D",
        "nominal": "#C9CDD4",
        "bayes": "#A3A1FF",
        "frequentist": "#F5A742",
        "alert": "#FF5C9A",
    },
}
# the opacity of a region over the background; a solid line of its color outlines it
FILL = 0.3
FONTS = {"text": "Source Sans 3", "code": "JetBrains Mono"}
