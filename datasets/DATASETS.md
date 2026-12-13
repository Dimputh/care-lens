# Raw data: MEPS download guide

The raw files are too large for GitHub. You only need them to rebuild the dataset and models from scratch;
the dashboard and tests run on the processed files already in this repository.

**Source:** Medical Expenditure Panel Survey (MEPS), Agency for Healthcare Research and Quality (AHRQ).
Public-use, de-identified, free to download, no application needed.

## Files needed

| File | Contents | Save as |
|---|---|---|
| [HC-225](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-225) | Panel 24 longitudinal file, 2019-2020 | `h225.xlsx` |
| [HC-234](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-234) | Panel 25 longitudinal file, 2020-2021 | `h234.xlsx` |
| [HC-213A](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-213A) | 2019 Prescribed Medicines | `h213a.xlsx` |
| [HC-220A](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-220A) | 2020 Prescribed Medicines | `h220a.xlsx` |

## Steps

1. Open each link and download the **Excel (.xlsx)** version of the data file.
2. Unzip the files into `datasets/meps/extracted/`:

   ```
   datasets/meps/extracted/
     h213a.xlsx
     h220a.xlsx
     h225.xlsx
     h234.xlsx
   ```
3. From the project folder, run `python run_all.py`. The first step converts the Excel files to parquet in
   `data/interim/`.
