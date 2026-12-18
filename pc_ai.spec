# PyInstaller build for the download-and-run app.
#   pyinstaller pc_ai.spec --noconfirm
# Makes dist/PC-Building-AI/ with the app and everything it needs.
from pathlib import Path

datas = [
    ("data/parts", "data/parts"),
    ("data/price_overrides.csv", "data"),
    ("data/parts_extra", "data/parts_extra"),
    ("tests/eval_questions.csv", "tests"),
]
if Path("release/model.pt").exists():
    datas.append(("release/model.pt", "release"))

a = Analysis(
    ["pc_ai.py"],
    datas=datas,
    hiddenimports=["rich.console", "rich.table", "rich.text"],
    excludes=["tkinter"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PC-Building-AI",
    console=True,
)
coll = COLLECT(exe, a.binaries, a.datas, name="PC-Building-AI")
