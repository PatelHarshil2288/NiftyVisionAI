
from pathlib import Path
import os
import csv
import json
import zipfile
import hashlib
from datetime import datetime

# ============================================================
# NiftyVisionAI — Project Inventory and Transfer Package
# Run from the project root:
# python prepare_transfer.py
# ============================================================

ROOT = Path(__file__).resolve().parent

INVENTORY_FILE = ROOT / "project_inventory.txt"
ZIP_FILE = ROOT / "NiftyVisionAI_transfer.zip"

# Keep the ZIP comfortably below the 20 MB upload limit.
MAX_UNCOMPRESSED_BYTES = 15 * 1024 * 1024

EXCLUDED_DIRS = {
    ".git", ".idea", ".vscode", "__pycache__",
    ".ipynb_checkpoints", "venv", ".venv", "env",
    ".conda", "node_modules", "site-packages",
    "recovery_staging_unadjusted",
    "recovery_staging_turnover_corrected"
}

EXCLUDED_SUFFIXES = {
    ".zip", ".rar", ".7z", ".tar", ".gz",
    ".parquet", ".feather", ".pkl", ".pickle",
    ".db", ".sqlite", ".exe", ".dll"
}

SOURCE_EXTENSIONS = {
    ".py", ".ipynb", ".md", ".txt", ".json",
    ".yaml", ".yml", ".toml", ".ini", ".cfg",
    ".css", ".js", ".html", ".sql"
}

MAX_NOTEBOOK_BYTES = 4 * 1024 * 1024
MAX_REPORT_FILE_BYTES = 2 * 1024 * 1024

def size_text(size):
    if size >= 1024 ** 3:
        return f"{size / 1024**3:.2f} GB"
    if size >= 1024 ** 2:
        return f"{size / 1024**2:.2f} MB"
    if size >= 1024:
        return f"{size / 1024:.2f} KB"
    return f"{size} bytes"

def safe_read_csv(path):
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace",
                       newline="") as f:
            reader = csv.reader(f)
            header = next(reader, [])
            sample = []
            for _, row in zip(range(3), reader):
                sample.append(row)
            return header, sample
    except Exception as e:
        return [], [f"Could not inspect CSV: {e}"]

def notebook_info(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        cells = data.get("cells", [])
        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        executed = sum(
            1 for c in code_cells
            if c.get("execution_count") is not None
        )
        errors = []
        for i, cell in enumerate(cells):
            for output in cell.get("outputs", []):
                if output.get("output_type") == "error":
                    errors.append(
                        f"Cell {i}: {output.get('ename')} - "
                        f"{output.get('evalue')}"
                    )
        return (
            f"Cells: {len(cells)}, Code cells: {len(code_cells)}, "
            f"Executed: {executed}, Stored errors: {len(errors)}",
            errors
        )
    except Exception as e:
        return f"Notebook inspection failed: {e}", []

def sha256_small_file(path):
    if path.stat().st_size > 5 * 1024 * 1024:
        return "Not calculated (file larger than 5 MB)"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

# ------------------------------------------------------------
# 1. Collect project files
# ------------------------------------------------------------

all_files = []
for current, dirs, files in os.walk(ROOT):
    dirs[:] = [
        d for d in dirs
        if d not in EXCLUDED_DIRS
    ]
    current_path = Path(current)

    for filename in files:
        path = current_path / filename
        try:
            if path.is_file():
                all_files.append(path)
        except OSError:
            pass

all_files.sort(key=lambda p: str(p).lower())

# ------------------------------------------------------------
# 2. Generate detailed TXT inventory
# ------------------------------------------------------------

lines = []
lines.append("=" * 75)
lines.append("NIFTYVISIONAI — COMPLETE PROJECT INVENTORY")
lines.append("=" * 75)
lines.append(f"Generated: {datetime.now().isoformat(timespec='seconds')}")
lines.append(f"Project root: {ROOT}")
lines.append(f"Total files scanned: {len(all_files)}")

total_size = sum(p.stat().st_size for p in all_files)
lines.append(f"Total scanned file size: {size_text(total_size)}")

# Folder summary
folder_sizes = {}
for path in all_files:
    relative = path.relative_to(ROOT)
    folder = str(relative.parent)
    folder_sizes[folder] = folder_sizes.get(folder, 0) + path.stat().st_size

lines.append("\n\n" + "=" * 75)
lines.append("FOLDER SIZE SUMMARY")
lines.append("=" * 75)

for folder, size in sorted(
    folder_sizes.items(), key=lambda x: x[1], reverse=True
):
    lines.append(f"{size_text(size):>14} | {folder}")

# Individual file inventory
lines.append("\n\n" + "=" * 75)
lines.append("ALL FILES — SIZE AND LOCATION")
lines.append("=" * 75)

for path in sorted(
    all_files, key=lambda p: p.stat().st_size, reverse=True
):
    relative = path.relative_to(ROOT)
    lines.append(
        f"{size_text(path.stat().st_size):>14} | {relative}"
    )

# CSV details
lines.append("\n\n" + "=" * 75)
lines.append("CSV DATASET DETAILS")
lines.append("=" * 75)

for path in all_files:
    if path.suffix.lower() == ".csv":
        header, sample = safe_read_csv(path)
        lines.append(f"\nFile: {path.relative_to(ROOT)}")
        lines.append(f"Size: {size_text(path.stat().st_size)}")
        lines.append(f"Columns ({len(header)}): {header}")
        lines.append(f"First 3 data rows: {sample}")
        lines.append(
            "Note: Full row count is not calculated in this inventory."
        )

# Notebook details
lines.append("\n\n" + "=" * 75)
lines.append("JUPYTER NOTEBOOK DETAILS")
lines.append("=" * 75)

for path in all_files:
    if path.suffix.lower() == ".ipynb":
        info, errors = notebook_info(path)
        lines.append(f"\nNotebook: {path.relative_to(ROOT)}")
        lines.append(info)
        for error in errors:
            lines.append(f"  ERROR: {error}")

# Python scripts
lines.append("\n\n" + "=" * 75)
lines.append("PYTHON SOURCE FILES")
lines.append("=" * 75)

for path in all_files:
    if path.suffix.lower() == ".py":
        lines.append(
            f"{path.relative_to(ROOT)} "
            f"({size_text(path.stat().st_size)})"
        )

# Key project configuration
lines.append("\n\n" + "=" * 75)
lines.append("KEY PROJECT FILES")
lines.append("=" * 75)

for name in [
    "README.md", "requirements.txt", "pyproject.toml",
    "environment.yml", "setup.py"
]:
    path = ROOT / name
    if path.exists():
        lines.append(f"FOUND: {name} — {size_text(path.stat().st_size)}")
    else:
        lines.append(f"NOT FOUND: {name}")

INVENTORY_FILE.write_text("\n".join(lines), encoding="utf-8")

# ------------------------------------------------------------
# 3. Select files for the transfer ZIP
# ------------------------------------------------------------

def transfer_priority(path):
    rel = path.relative_to(ROOT)
    parts = rel.parts
    name = path.name.lower()
    ext = path.suffix.lower()

    if name in {"readme.md", "requirements.txt", "environment.yml"}:
        return 0

    if "src" in parts and ext in SOURCE_EXTENSIONS:
        return 1

    if ("dashboard" in parts or "dashboard_v2" in parts):
        if ext in SOURCE_EXTENSIONS:
            return 2

    if ext == ".ipynb" and path.stat().st_size <= MAX_NOTEBOOK_BYTES:
        return 3

    if ext == ".py":
        return 4

    if "reports" in parts and path.stat().st_size <= MAX_REPORT_FILE_BYTES:
        return 5

    if ext in {".json", ".csv", ".xlsx", ".png", ".jpg", ".jpeg", ".pdf"}:
        if path.stat().st_size <= MAX_REPORT_FILE_BYTES:
            return 6

    return 99

candidates = []
for path in all_files:
    if path in {INVENTORY_FILE, ZIP_FILE}:
        continue

    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        continue

    priority = transfer_priority(path)
    if priority < 99:
        candidates.append((priority, path))

candidates.sort(key=lambda x: (x[0], str(x[1]).lower()))

selected = []
used_bytes = 0
skipped = []

for priority, path in candidates:
    file_size = path.stat().st_size

    if used_bytes + file_size <= MAX_UNCOMPRESSED_BYTES:
        selected.append(path)
        used_bytes += file_size
    else:
        skipped.append(path)

# ------------------------------------------------------------
# 4. Create ZIP
# ------------------------------------------------------------

with zipfile.ZipFile(
    ZIP_FILE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
) as zf:

    for path in selected:
        archive_name = path.relative_to(ROOT).as_posix()
        zf.write(path, archive_name)

    # Add a manifest describing the selected files
    manifest = [
        "NIFTYVISIONAI TRANSFER PACKAGE",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"Project root: {ROOT}",
        "",
        "Included files:"
    ]

    manifest.extend(
        f"{p.relative_to(ROOT)} | {size_text(p.stat().st_size)}"
        for p in selected
    )

    manifest += ["", "Excluded because of size limit:"]
    manifest.extend(
        f"{p.relative_to(ROOT)} | {size_text(p.stat().st_size)}"
        for p in skipped
    )

    zf.writestr("TRANSFER_MANIFEST.txt", "\n".join(manifest))

# ------------------------------------------------------------
# 5. Final report
# ------------------------------------------------------------

zip_size = ZIP_FILE.stat().st_size

print("\n" + "=" * 65)
print("PROJECT TRANSFER PREPARATION COMPLETE")
print("=" * 65)
print(f"Inventory: {INVENTORY_FILE}")
print(f"ZIP package: {ZIP_FILE}")
print(f"Files scanned: {len(all_files)}")
print(f"Files included in ZIP: {len(selected)}")
print(f"Files skipped by size limit: {len(skipped)}")
print(f"ZIP size: {size_text(zip_size)}")
print(f"Inventory size: {size_text(INVENTORY_FILE.stat().st_size)}")

if zip_size < 20 * 1024 * 1024:
    print("\nZIP STATUS: BELOW 20 MB — READY TO UPLOAD")
else:
    print("\nZIP STATUS: ABOVE 20 MB — DO NOT UPLOAD YET")
    print("We will adjust the package after reviewing the inventory.")

print("\nPlease upload BOTH generated files:")
print("1. project_inventory.txt")
print("2. NiftyVisionAI_transfer.zip")
