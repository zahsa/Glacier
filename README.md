# Binary Mask Integration

This branch is currently a project scaffold for adding binary glacier/snow masks.

## Current status

There is no implementation, test, dataset, or generated image committed on this branch. The tracked directories contain only placeholders:

```text
analysis/   planned analysis and visual validation
data/       planned local/sample data area
method/     planned mask-generation implementation
test/       planned automated tests
```

## Intended completion criteria

A future implementation should document the source label format, class definitions, thresholding or rasterization method, nodata handling, spatial alignment, output variable name and dtype, and validation plots. Tests should cover shape/CRS alignment and confirm that the resulting mask contains only valid class values.

No data imagery is available to embed yet.
