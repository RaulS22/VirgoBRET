from zipfile import ZipFile
from collections import defaultdict

archive = "TERZ_HHx_center_sta05lta60/TERZ_HHx_center_sta05lta60.zip"

sizes = defaultdict(lambda: [0, 0])

with ZipFile(archive, "r") as z:
    for info in z.infolist():
        if info.is_dir():
            continue

        folder = info.filename.split("/")[0]

        sizes[folder][0] += info.compress_size
        sizes[folder][1] += info.file_size

print(f"{'Folder':65s} {'Compressed (GiB)':>18s} {'Uncompressed (GiB)':>20s}")

for folder, (compressed, uncompressed) in sorted(sizes.items()):
    print(
        f"{folder:65s} "
        f"{compressed / 1024**3:18.2f} "
        f"{uncompressed / 1024**3:20.2f}"
    )