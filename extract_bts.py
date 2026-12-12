import glob
import os
import pandas as pd

base = os.path.dirname(os.path.abspath(__file__))
raw = os.path.join(base, "raw")
out_csv = os.path.join(base, "bts_2015_jan_nov.csv")

if os.path.exists(out_csv):
    os.remove(out_csv)  # start fresh

files = sorted(f for f in glob.glob(os.path.join(raw, "ontime.td.2015*.asc"))
               if "201512" not in f)
print("Files to convert:", len(files))

total = 0
for f in files:
    month_rows = 0
    for chunk in pd.read_csv(f, sep="|", header=None, dtype=str,
                             encoding="latin-1", chunksize=500_000):
        chunk.to_csv(out_csv, mode="a", header=False, index=False)
        month_rows += len(chunk)
    total += month_rows
    print(os.path.basename(f), "rows:", month_rows)

print("Total rows:", total)


import os
import pandas as pd

base = os.path.dirname(os.path.abspath(__file__))
check = pd.read_csv(os.path.join(base, "bts_2015_jan_nov.csv"),
                    header=None, nrows=5, dtype=str)
print("Columns per row:", check.shape[1])
print(check.iloc[0, :12].tolist())


import os
import pandas as pd

base = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(base, "bts_2015_jan_nov.csv")
sample = pd.read_csv(src, header=None, nrows=1_000_000, dtype=str)
sample.to_excel(os.path.join(base, "bts_2015_sample_1M.xlsx"), index=False)
print("Excel sample saved:", sample.shape)