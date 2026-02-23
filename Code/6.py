import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from zipfile import ZipFile

# ========= 配置 =========
xlsx_path = "/mnt/data/Site10：2005-2025.xlsx"
K = 10000.0
start_year, end_year = 2005, 2025
pred_start, pred_end = 2026, 2200

# ========= 模型：标准 Logistic，K 固定 =========
def logistic_fixedK(year, r, y0, K=10000.0):
    return K / (1.0 + np.exp(-r * (year - y0)))

def fit_site_logistic(years, values, K=10000.0):
    x = np.asarray(years, dtype=float)
    y = np.asarray(values, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 4:
        return None

    # 初值 + 边界（r>0，y0 给足够宽的范围）
    p0 = [0.15, float(np.median(x))]
    bounds = ([1e-6, x.min() - 100], [5.0, x.max() + 100])

    popt, _ = curve_fit(
        lambda t, r, y0: logistic_fixedK(t, r, y0, K=K),
        x, y, p0=p0, bounds=bounds, maxfev=200000
    )
    r_hat, y0_hat = popt
    y_fit = logistic_fixedK(x, r_hat, y0_hat, K=K)

    ss_res = float(np.sum((y - y_fit) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    rmse = float(np.sqrt(np.mean((y - y_fit) ** 2)))

    return {"r": float(r_hat), "y0": float(y0_hat), "R2": float(r2), "RMSE": rmse}

# ========= 读取：你这个文件是“第一列年份 + 10列站点” =========
sheets = pd.read_excel(xlsx_path, sheet_name=None)
df = sheets[list(sheets.keys())[0]].copy()

# 年份列：优先找 Year/年份，否则默认第一列
year_col = None
for c in df.columns:
    if str(c).strip().lower() in ("year", "年份"):
        year_col = c
        break
if year_col is None:
    year_col = df.columns[0]  # 你的文件是 Unnamed: 0

df[year_col] = pd.to_numeric(df[year_col], errors="coerce")

site_cols = [c for c in df.columns if c != year_col]

years_fit = np.arange(start_year, end_year + 1)
years_pred = np.arange(pred_start, pred_end + 1)

fit_table = pd.DataFrame({"Year": years_fit})
pred_table = pd.DataFrame({"Year": years_pred})
params_rows = []

plots_dir = Path("/mnt/data/plots")
plots_dir.mkdir(parents=True, exist_ok=True)

for site in site_cols:
    tmp = df[[year_col, site]].copy()
    tmp.columns = ["Year", "Value"]
    tmp["Year"] = pd.to_numeric(tmp["Year"], errors="coerce")
    tmp["Value"] = pd.to_numeric(tmp["Value"], errors="coerce")
    tmp = tmp[(tmp["Year"] >= start_year) & (tmp["Year"] <= end_year)]

    aligned = pd.DataFrame({"Year": years_fit}).merge(tmp, on="Year", how="left")

    stats = fit_site_logistic(aligned["Year"].values, aligned["Value"].values, K=K)
    if stats is None:
        continue

    y_fit = logistic_fixedK(years_fit, stats["r"], stats["y0"], K=K)
    y_pred = logistic_fixedK(years_pred, stats["r"], stats["y0"], K=K)

    fit_table[f"{site}_Actual"] = aligned["Value"].values
    fit_table[f"{site}_Fit"] = y_fit

    pred_table[f"{site}_Pred"] = y_pred

    params_rows.append({"Site": str(site), "K": int(K), **stats})

    # 输出图
    safe_site = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(site))
    plt.figure()
    plt.scatter(aligned["Year"].values, aligned["Value"].values, label="Actual (2005-2025)")
    plt.plot(years_fit, y_fit, label="Fitted")
    plt.plot(years_pred, y_pred, label="Forecast (2026-2200)")
    plt.title(f"Logistic Forecast (K={int(K)}) - {site}")
    plt.xlabel("Year")
    plt.ylabel("N (Attempts)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / f"{safe_site}_K{int(K)}.png", dpi=200)
    plt.close()

params_df = pd.DataFrame(params_rows).sort_values("Site").reset_index(drop=True)

# 导出 Excel（英文文件名）
out_xlsx = Path("/mnt/data/Forecast_Logistic_K10000.xlsx")
with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
    params_df.to_excel(writer, index=False, sheet_name="Fit_Params")
    fit_table.to_excel(writer, index=False, sheet_name="Fit_2005_2025")
    pred_table.to_excel(writer, index=False, sheet_name="Forecast_2026_2200")

# 打包图
zip_path = Path("/mnt/data/Forecast_Plots_K10000.zip")
with ZipFile(zip_path, "w") as z:
    for p in sorted(plots_dir.glob("*.png")):
        z.write(p, arcname=p.name)

print("Done.")
print("Excel:", out_xlsx)
print("Plots zip:", zip_path)
print(params_df)
