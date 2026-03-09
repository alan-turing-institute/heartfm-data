import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pydicom
from matplotlib.pyplot import axes


def safe_get(ds, name, default=None):
    return getattr(ds, name, default)


def load_series(path):
    paths = os.listdir(path)

    items = []

    for fp in paths:
        try:
            fp = os.path.join(path, fp)
            ds = pydicom.dcmread(fp, stop_before_pixels=False, force=True)
            if not hasattr(ds, "pixel_array"):
                continue

            inst = safe_get(ds, "InstanceNumber", None)
            trig = safe_get(ds, "TriggerTime", None)
            ipp = safe_get(ds, "PixelSpacing", None)
            desc = safe_get(ds, "SeriesDescription", None)
            slice_ = safe_get(ds, "SliceLocation", None)

            img = ds.pixel_array.astype(np.float32)

            lo, hi = np.percentile(img, q=(1, 99))
            img = np.clip((img - lo) / (hi - lo + 1e-6), a_min=0, a_max=1)

            items.append(
                {
                    "path": fp,
                    "inst": inst if inst is not None else 10**9,
                    "trig": trig if trig is not None else 10**9,
                    "ipp": ipp,
                    "desc": desc,
                    "slice": slice_ if slice_ is not None else 10**9,
                    "img": img,
                }
            )

        except Exception as e:
            print(e)
            continue

    items.sort(key=lambda x: (x["slice"], x["trig"]))
    return items


def plot_grid(items, cols=8, figsize_scale=2.0, title=None):
    n = len(items)
    if n == 0:
        print("no data")
        return

    rows = math.ceil(n / cols)
    fig_w = cols * figsize_scale
    fig_h = rows * figsize_scale
    fig, axes = plt.subplots(rows, cols, figsize=[fig_w, fig_h])
    axes = np.array(axes).reshape(-1)

    series_desc = items[0]["desc"]
    if title is None:
        title = f"{series_desc} - {n} images"

    for ax_i, ax in enumerate(axes):
        ax.axis("off")
        if ax_i >= n:
            continue

        it = items[ax_i]
        ax.imshow(it["img"], cmap="gray")
        sl = it["slice"] if it["slice"] != 10**9 else None
        trig = it["trig"] if it["trig"] != 10**9 else None
        label = []
        if sl is not None:
            label.append(f"slice:{sl}")
        if trig is not None:
            label.append(f"TRIG:{trig}")
        ax.set_title(" ".join(label), fontsize=8)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{title}.png")
    plt.close()

if __name__ == "__main__":

    study = "study_01"

    dicom_dir = f"outputs/scmr_dummy/{study}/dicom/"
    series_paths = os.listdir(dicom_dir)

    if not os.path.exists(f'{study}'):
        os.mkdir(f'{study}')

    for series_path in series_paths:
        full_series_path = os.path.join(dicom_dir, series_path)

        items = load_series(full_series_path)
        if len(items) == 0:
            continue

        desc = items[0]['desc'] if items[0]['desc'] is not None else series_path
        view = np.unique([i['desc'] for i in items])[0]

        plot_grid(items, cols=8, figsize_scale=2.0,
                  title=f"{study}/{study}_{series_path}_{view}")