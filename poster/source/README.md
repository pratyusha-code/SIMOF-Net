# ICVGIP 2026 poster source: "The Person Behind the Signal"

Regenerates the 36 x 48 in (91.4 x 121.9 cm) portrait poster in `../Mitra_SIMOF-Net_ICVGIP2026_Poster.pdf`.

```
build_poster.py        -> output/SIMOF-Net_ICVGIP2026_poster.pdf   (print-ready PDF, built directly)
build_poster_pptx.py   -> output/SIMOF-Net_ICVGIP2026_poster.pptx  (editable PowerPoint, same content)
make_qr.py             -> assets/qr_project.png                    (QR code for the project page)
assets/                logos (IIIT-H, ICVGIP 2026), figures, QR code
```

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python build_poster.py          # PDF
python build_poster_pptx.py     # PPTX
```

Fonts: the layout uses Georgia (ships with macOS and Windows). Point `POSTER_FONT_DIR`
at a folder containing `Georgia.ttf`, `Georgia Bold.ttf`, `Georgia Italic.ttf` if it is
not at `/System/Library/Fonts/Supplemental/`.

## Where to edit

- **Text, tables, numbers:** the `c1.section(...)`, `c2.section(...)`, `c3.section(...)`
  calls in each script. Column 1 = motivation, overview, contributions, protocol,
  take-aways; column 2 = architecture, personal-reference MLP, egoEMOTION and CEAP/CASE
  results; column 3 = adversary, missing modalities, transfer, and the QR box.
- **Authors, affiliations, banner:** the header block near the top of each script.
- **QR / project page link:** run `python make_qr.py <url>` (default is the project page,
  https://pratyusha-code.github.io/projects/simof-net/), then update the URL text in
  `code_section` (PDF script) and the `"qr"` item (PPTX script).
- **Figures:** replace files in `assets/`.
- The PDF builder measures text and sizes boxes automatically and prints column bottoms;
  the PPTX builder estimates text height, so check boxes in PowerPoint after building.

Edits made by hand in PowerPoint or a PDF editor are not captured by these scripts.
