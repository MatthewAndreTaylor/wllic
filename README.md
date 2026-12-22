# WLLIC

Warp Lossless Image Coding.

GPU lossless RGB codec. Each tile predicts with the JPEG-LS gradient, writes a run for exact hits, and Rice-codes the remaining residuals.

## Install

```text
uv sync --extra pillow
```

Pillow is optional for the codec. The benchmark uses it to load the JPEG photos and to compare against PNG.

## Benchmark

Needs an NVIDIA GPU.

```text
uv run python benchmarks/run.py
```

That writes `benchmarks/artifacts/results.json` and the SVG charts below. To rebuild the charts from an existing JSON file:

```text
uv run python benchmarks/report.py
```

The run uses seven 1920x1080 RGB images: six Wikimedia photos and one synthetic photo. WLLIC is timed on each tile shape in the sweep. The default encode/decode tile is 16x16. Kernel times come from CUDA events over 30 iterations after warmup. Wall times are host `encode`/`decode` over 20 iterations, including copies and packing. PNG is Pillow at the default `compress_level` 6. QOI is the reference `qoi.h` codec built with `/O2`.

The charts report medians across the seven images:

- **Encode and decode time**: wall-clock milliseconds for WLLIC 16x16, QOI, and PNG.
- **Encoded file size**: megabytes per image for the same three codecs.
- **Wall time by tile shape**: encode plus decode for each tile width x height. Green marks the 16x16 default.
- **Encoded file size by tile shape**: median complete file size for each tile width x height, including the header and tile offset table. Green marks the 16x16 default. The dashed line is the median PNG size.

Smaller size and lower time are better. Uncompressed 1080p RGB is 6.221 MB.

<!-- benchmarks:start -->
![Median encode and decode time](benchmarks/artifacts/time-by-codec.svg)

![Encoded file size by image](benchmarks/artifacts/size-by-image.svg)

![End-to-end wall time by tile shape](benchmarks/artifacts/wall-by-tile.svg)

![Total encoded file size by tile shape](benchmarks/artifacts/size-by-tile.svg)
<!-- benchmarks:end -->

## Nsight benchmarks

Warp divergence benchmarks use Nsight Compute. It needs readable GPU performance counters:

```text
uv run python benchmarks/divergence.py
```

The chart reports average active threads per issued warp instruction, out of 32, for 16x16 encode and decode on the same 1080p inputs plus zeros, noise, and checkerboard tiles. A 3x3 convolution kernel is the full-warp baseline. Rebuild the chart from an existing JSON file with `uv run python benchmarks/divergence.py --chart-only`. The checkerboard alternates all-zero 16x16 tiles with random-noise tiles, so neighboring lanes in a warp take different run and residual paths.

<!-- nsight_benchmarks:start -->
![Active threads per issued warp instruction](benchmarks/artifacts/warp-divergence.svg)
<!-- nsight_benchmarks:end -->

## License

MIT. See [LICENSE](LICENSE).

## Citations

```tex
@article{Weinberger_2000,
  author  = {Weinberger, Marcelo J. and Seroussi, Gadiel and Sapiro, Guillermo},
  title   = {The {LOCO-I} Lossless Image Compression Algorithm: Principles and Standardization into {JPEG-LS}},
  journal = {IEEE Transactions on Image Processing},
  year    = {2000},
  volume  = {9},
  number  = {8},
  pages   = {1309--1324},
  doi     = {10.1109/83.855427}
}

@techreport{ITUTT87,
  author      = {{ITU-T}},
  title       = {Information technology -- Lossless and near-lossless compression of continuous-tone still images -- Baseline},
  institution = {International Telecommunication Union},
  type        = {Recommendation},
  number      = {T.87},
  year        = {1998},
  month       = jun,
  note        = {Also published as ISO/IEC 14495-1}
}

@article{Elias_1975,
  author  = {Elias, Peter},
  title   = {Universal Codeword Sets and Representations of the Integers},
  journal = {IEEE Transactions on Information Theory},
  year    = {1975},
  volume  = {21},
  number  = {2},
  pages   = {194--203},
  doi     = {10.1109/TIT.1975.1055349}
}

@techreport{Rice_1979,
  author      = {Rice, Robert F.},
  title       = {Some Practical Universal Noiseless Coding Techniques},
  institution = {Jet Propulsion Laboratory},
  type        = {JPL Publication},
  number      = {79-22},
  year        = {1979},
  month       = mar,
  address     = {Pasadena, CA}
}

@misc{Szablewski_2021_QOI,
  author       = {Szablewski, Dominic},
  title        = {QOI: The Quite OK Image Format},
  year         = {2021},
  howpublished = {\url{https://github.com/phoboslab/qoi}}
}

@misc{warp2022,
  title        = {Warp: A High-performance Python Framework for GPU Simulation and Graphics},
  author       = {Macklin, Miles},
  month        = {March},
  year         = {2022},
  note         = {NVIDIA GPU Technology Conference (GTC)},
  howpublished = {\url{https://github.com/nvidia/warp}}
}
```
