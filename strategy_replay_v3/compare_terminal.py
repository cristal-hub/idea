"""Сверка индикаторов с терминалом. Только диагностика, без сделок."""
import argparse
from pathlib import Path
import pandas as pd
from core.config import load_profile
from core.data import load_candles
from run_backtest import compute_indicators, resolve_config_path
from diagnose_bst_open import opening_states

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="B.yaml")
    p.add_argument("--date", default="2026-11-19")
    p.add_argument("--start", default="13:00")
    p.add_argument("--end", default="15:00")
    a = p.parse_args()
    cfg = load_profile(resolve_config_path(a.config))
    df = load_candles(cfg["data_csv"])
    ind = compute_indicators(df, cfg)
    _, op = opening_states(*(df[k].to_numpy(dtype=float) for k in ("high","low","close","open")),
                           int(cfg["st_fast_atr_length"]), float(cfg["st_fast_factor"]))
    t = df["begin"]
    start, end = pd.Timestamp(a.date+" "+a.start), pd.Timestamp(a.date+" "+a.end)
    ix = df.index[(t >= start) & (t <= end)]
    if not len(ix):
        raise SystemExit("Нет свечей в указанном интервале. Проверьте дату и часовой пояс CSV.")
    rows = []
    for i in ix:
        if i == 0:
            continue
        row = {"time": str(t.iloc[i]), **{k: df[k].iloc[i] for k in ("open","high","low","close")},
               "bst_prev": ind["st_fast_dir"][i-1], "bst_open_model": op[i],
               "bst_close": ind["st_fast_dir"][i], "bst_line_close": ind["st_fast_line"][i],
               "mst_prev": ind["st_slow_dir"][i-1], "mst_close": ind["st_slow_dir"][i],
               "mst_line_close": ind["st_slow_line"][i],
               "macd_close": ind["macd_line"][i], "macd_signal_close": ind["macd_signal"][i]}
        rows.append(row)
    out = Path("reports/terminal_compare")
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    dest = out / (a.date + "_indicators.csv")
    table.to_csv(dest, index=False, encoding="utf-8-sig")
    print("Диагностика, не подтверждение совпадения с терминалом. Время как в CSV.")
    print("Файл:", dest)
    print(table.to_string(index=False))
    print("open_model — модель первого тика, не фактический сигнал терминала.")
    print("close — значения после закрытия свечи; не использовать для входа на её открытии.")

if __name__ == "__main__":
    main()
