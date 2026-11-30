# msentity

![Logo](https://raw.githubusercontent.com/MotohiroOGAWA/msentity/main/media/icon.png)

[![PyPI](https://img.shields.io/pypi/v/msentity)](https://pypi.org/project/msentity/)
[![Python](https://img.shields.io/pypi/pyversions/msentity)](https://pypi.org/project/msentity/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/MotohiroOGAWA/msentity/blob/main/LICENSE)

A Python library for managing, processing, and exchanging mass spectrometry datasets, powered by a native C++ library.

## Features

- Unified data model for mass spectra, peaks, and metadata.
- Reading and writing MSDS, MSP, MGF, TSV, and CSV files.
- Efficient peak storage and dataset views.
- Integration with NumPy, Apache Arrow, and pandas.
- Cross-language compatibility with C++, C, Java, and C#.

## Installation

```bash
pip install msentity
```

To enable Apache Arrow and pandas integration:

```bash
pip install "msentity[arrow]"
```

## Quick start

```python
import msentity as ms

# Load a spectral dataset
ds = ms.load("example.msp")

# Access metadata
names = ds["Name"]

# Access spectrum peaks
mz = ds[0].mz

# Save the dataset
ds.save("example.msds")
```

## Supported file formats

| Format | Extension |
|---|---|
| Mass Spectrometry Dataset | `.msds` |
| MSP | `.msp` |
| Mascot Generic Format | `.mgf` |
| Tab-separated values | `.tsv` |
| Comma-separated values | `.csv` |

## Requirements

- Python 3.10 or later
- NumPy
- Linux x86-64 or Windows x86-64 for prebuilt wheels

## Related projects

- [msentity-similarity](https://github.com/MotohiroOGAWA/msentity-similarity): Mass spectrum similarity calculation and spectral library search.

## Documentation

- [GitHub repository](https://github.com/MotohiroOGAWA/msentity)
- [Installation guide](https://github.com/MotohiroOGAWA/msentity/blob/main/docs/install.md)
- [Python API](https://github.com/MotohiroOGAWA/msentity/blob/main/docs/bindings.md)
- [MSDS file format](https://github.com/MotohiroOGAWA/msentity/blob/main/docs/format/msds.md)

## License

MIT License.