"""Regenerate assets/qr_project.png (run again if the URL changes).

    python make_qr.py [url] [output-name]
"""
import os, sys, qrcode
url = sys.argv[1] if len(sys.argv) > 1 else "https://pratyusha-code.github.io/projects/simof-net/"
name = sys.argv[2] if len(sys.argv) > 2 else "qr_project.png"
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", name)
qrcode.make(url, box_size=20, border=2, error_correction=qrcode.constants.ERROR_CORRECT_M).save(out)
print("wrote", out, "->", url)
