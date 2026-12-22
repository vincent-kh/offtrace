# Project page

The static website of "Where Do VLMs Lose the Line?". It is published with GitHub Pages by
[`.github/workflows/pages.yml`](../.github/workflows/pages.yml), which uploads this folder as it is,
at https://vincent-kh.github.io/offtrace/.

To view it locally, run `python3 -m http.server -d page` from the repository root and open http://localhost:8000.

## Files

- `index.html`: the page.
- `static/css/index.css`: the template style, with the changes for this page at the end.
- `static/images/`: the figures, taken from the poster. `depth.png`, `fix.png` and `gap.png` are rendered from its PDF figures.
- `static/pdfs/poster.pdf`: the poster.

## Licenses and credits

- **Page template.** The page is built on the `original-version` branch of the
  [Academic Project Page Template](https://github.com/eliahuhorwitz/Academic-project-page-template) by Eliahu Horwitz,
  which was adopted from the [Nerfies](https://nerfies.github.io) project page. Its layout follows the
  [ProbeGen page](https://vision.huji.ac.il/probegen/). The template is licensed under
  [CC BY-SA 4.0](http://creativecommons.org/licenses/by-sa/4.0/). We changed its content and added styles,
  so this website (`index.html` and `static/css/index.css`) is shared under the same license, as the page footer states.
- **Bulma** (`static/css/bulma.min.css`): MIT License, https://github.com/jgthms/bulma.
- **bulma-carousel** (`static/css/bulma-carousel.min.css`, `static/js/bulma-carousel.min.js`): MIT License, https://github.com/Wikiki/bulma-carousel.
- **Font Awesome Free 5.15.1**: the two icons in `index.html` (`file-pdf` and `github`) are its SVG paths, inlined. Icons CC BY 4.0, https://fontawesome.com/license/free.
- **Loaded from CDNs:** jQuery (MIT) and Google Fonts.
- **Figures, poster and text** are the work of the project team. The fonts in the figures are XCharter.
