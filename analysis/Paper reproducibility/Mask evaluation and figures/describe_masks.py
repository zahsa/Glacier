"""Table of every variable and attribute written by generate_pooled_masks.py.

Reads one delivered .nc and emits the same table as markdown and as IEEEtran
LaTeX, so the numbers in the manuscript come from the file rather than from the
generator source or an email.

    python3 describe_masks.py [patch.nc] [-o OUTDIR]
"""
import argparse, glob, os
import numpy as np
import netCDF4 as nc

DEFAULT_ROOT = os.path.expanduser("~/Greenland_data_pooled_mask")

# Meanings. Attributes not listed fall back to the file's own long_name.
MEANING = {
    "band_data":    "Landsat 8 C2 L2 surface reflectance, 6 bands, copied unchanged from the source patch",
    "lat":          "Per-pixel latitude (EPSG:4326), copied unchanged",
    "lon":          "Per-pixel longitude (EPSG:4326), copied unchanged",
    "mask_glacier": "Binary glacier pseudo-label: 1 where S >= threshold and the pixel is valid",
    "mask_score":   "Continuous fused score S (soft pseudo-label); NaN where the pixel is invalid",
    "mask_valid":   "1 where NDSI and NDWI are both computable. Bands are clamped to >= 0 and both "
                    "denominators floored at 0.01, so the only way an index is non-finite is a "
                    "non-finite band: in practice this is a data-coverage flag, not a quality flag",
}
ATTR_MEANING = {
    "config":        "Index configuration selected by the pooled fit",
    "threshold":     "Greenland-calibrated decision threshold on S (the DL4GAM threshold is 0.514264 and is NOT used here)",
    "intercept_z":   "Intercept of the linear fit on standardised indices",
    "weight_ndsi":   "Weight on standardised NDSI",
    "weight_ndwi":   "Weight on standardised NDWI (negative: water suppression)",
    "mean_ndsi":     "Training-set mean used to standardise NDSI",
    "std_ndsi":      "Training-set standard deviation used to standardise NDSI",
    "mean_ndwi":     "Training-set mean used to standardise NDWI",
    "std_ndwi":      "Training-set standard deviation used to standardise NDWI",
    "source":        "Provenance tag for the fit",
    "source_detail": "How the weights were fitted",
    "note":          "Labelling-time caveat",
    "flag_values":   "CF flag values",
    "flag_meanings": "CF flag meanings",
    "long_name":     "CF long name",
    "band_order":    "Band order within band_data",
}
DTYPE = {"i1": "int8", "f4": "float32", "f8": "float64", "i2": "int16", "i4": "int32"}


def fmt(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return "[" + ", ".join(fmt(x) for x in np.asarray(v).ravel()) + "]"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.6g}"
    return str(v)


def rows(path):
    d = nc.Dataset(path)
    out = []
    for name, var in d.variables.items():
        dt = DTYPE.get(var.dtype.str.lstrip("<>|"), str(var.dtype))
        out.append(("variable", name, dt, "x".join(str(s) for s in var.shape),
                    MEANING.get(name, getattr(var, "long_name", "")), ""))
        for a in var.ncattrs():
            if a == "_FillValue":
                continue
            val = var.getncattr(a)
            fixed = fmt(val) if not isinstance(val, str) or len(val) < 200 else ""
            out.append(("attribute", f"{name}.{a}", type(val).__name__.replace("str_", "str"),
                        "", ATTR_MEANING.get(a, ""), fixed))
    d.close()
    return out


def markdown(r):
    L = ["| kind | name | dtype | shape | meaning | value where fixed |",
         "|---|---|---|---|---|---|"]
    for k, n, t, s, m, v in r:
        L.append(f"| {k} | `{n}` | {t} | {s} | {m} | {'`'+v+'`' if v else ''} |")
    return "\n".join(L)


def latex(r):
    esc = lambda s: (s.replace("\\", r"\textbackslash ").replace("_", r"\_")
                      .replace("%", r"\%").replace("&", r"\&").replace(">=", r"$\geq$"))
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Variables and attributes written into every patch of the pooled"
         r" NDSI+NDWI pseudo-label dataset.}", r"\label{tab:maskvars}",
         r"\begin{tabular}{llll}", r"\hline",
         r"Name & Type & Meaning & Value \\", r"\hline"]
    for k, n, t, s, m, v in r:
        L.append(f"\\texttt{{{esc(n)}}} & {esc(t)}{(' '+s) if s else ''} & {esc(m)} & "
                 f"{('\\texttt{'+esc(v)+'}') if v else '--'} \\\\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("patch", nargs="?")
    ap.add_argument("-o", "--outdir", default=".")
    a = ap.parse_args()
    p = a.patch or sorted(glob.glob(os.path.join(DEFAULT_ROOT, "2020", "summer", "*.nc")))[0]
    r = rows(p)
    os.makedirs(a.outdir, exist_ok=True)
    for name, text in (("mask_variables.md", f"Generated from `{p}`\n\n" + markdown(r)),
                       ("mask_variables.tex", latex(r))):
        open(os.path.join(a.outdir, name), "w").write(text + "\n")
    print(markdown(r))
    print(f"\nwrote mask_variables.md and mask_variables.tex to {a.outdir}  (source: {p})")
