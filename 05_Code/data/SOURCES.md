# Input datasets

All three files are read-only inputs to `data_pipeline.py` (paths in `../config.py`). They were copied unchanged from two public MIT-licensed projects.

| File | Content | Source |
|------|---------|--------|
| `merged_enso.csv` | Monthly ENSO indices 1982-2024 (SST, SST_Anomaly, SOI, ONI, ...). The source ONI column is corrupt; the pipeline rebuilds ONI from `SST_Anomaly`. | ENSOcast by Dylan Dsouza (MIT License, Copyright (c) 2025 Dylan Dsouza) |
| `KRS_wri_jan2011_dec2020.csv` | KRS reservoir daily records 2011-2020: rainfall, storage, level, inflow, outflow, temperature (from India-WRIS) | reservoir-water-level-forecasting by mehak6569 (MIT License, Copyright (c) 2021 mehak6569), `data/processed/WRI/` |
| `KRS_pr_1991_2020_76.5724_12.4255.csv` | World Bank Climate Knowledge Portal monthly rainfall at the KRS point, 1991-2020 (reference column only) | same project, `data/raw/World Bank Monthly Temperature rainfall data/` |

MIT License notice (applies to the files above, as distributed by their authors):

> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
