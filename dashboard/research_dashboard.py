"""Interactive stock, portfolio, volatility, and model research dashboard."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html, dash_table


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
PIT = PROCESSED / "task2_point_in_time"
PRICE_FILE = PROCESSED / "nifty50_features_v2.csv"
BENCHMARK_FILE = PIT / "nifty50_benchmark_data.csv"
SELECTION_FILE = PIT / "annual_stock_selections.csv"
VOLATILITY_PREDICTIONS_FILE = PROCESSED / "volatility_forecast_test_predictions.csv"
VOLATILITY_METRICS_FILE = PROCESSED / "volatility_forecast_test_metrics.csv"
IMPORTANCE_FILE = PROCESSED / "volatility_indicator_permutation_importance.csv"
ASSOCIATIONS_FILE = PROCESSED / "volatility_indicator_test_associations.csv"
PORTFOLIO_METRICS_FILE = PIT / "portfolio_final_performance_metrics.csv"
PORTFOLIO_DAILY_FILE = PIT / "portfolio_benchmark_comparison_daily.csv"
EVENT_METRICS_FILE = PROCESSED / "final_test_comparison_niftyvision_env_v2.csv"

COLORS = {
    "navy": "#14243A",
    "blue": "#3478F6",
    "teal": "#10A88A",
    "purple": "#8064D8",
    "orange": "#E9912E",
    "red": "#D95B62",
    "muted": "#68778B",
    "grid": "#E6EBF2",
}
INDICATOR_LABELS = {
    "ATR_14_Pct": "ATR / price",
    "Drawdown_63D": "63-session drawdown",
    "Volatility_21D_Annualized": "21-session volatility",
    "Intraday_Range_Pct": "Intraday range",
    "Overnight_Gap_Abs": "Overnight gap",
    "Volume_Spike_Log_Ratio": "Volume spike",
    "Abs_Daily_Return": "Absolute daily return",
}


def load_csv(path, **kwargs):
    if not path.exists():
        raise FileNotFoundError(
            f"Required dashboard input is missing: {path}. "
            "Run the preparation commands in README.md from the repository root."
        )
    return pd.read_csv(path, **kwargs)


prices = load_csv(PRICE_FILE, parse_dates=["Date"])
prices = prices.loc[:, ["Date", "Symbol", "Close", "Daily_Return", "Volatility_21D_Annualized"]].copy()
for col in ["Close", "Daily_Return", "Volatility_21D_Annualized"]:
    prices[col] = pd.to_numeric(prices[col], errors="coerce")
prices = prices.dropna(subset=["Date", "Symbol", "Close"])
prices = prices.sort_values(["Symbol", "Date"])
prices["Drawdown"] = prices["Close"] / prices.groupby("Symbol")["Close"].cummax() - 1

benchmark = load_csv(BENCHMARK_FILE, parse_dates=["Date"])
selections = load_csv(SELECTION_FILE)
volatility_predictions = load_csv(VOLATILITY_PREDICTIONS_FILE, parse_dates=["Date", "Target_Date"])
volatility_metrics = load_csv(VOLATILITY_METRICS_FILE)
importance = load_csv(IMPORTANCE_FILE)
associations = load_csv(ASSOCIATIONS_FILE).set_index("Indicator")
portfolio_metrics = load_csv(PORTFOLIO_METRICS_FILE).set_index("Series")
portfolio_daily = load_csv(PORTFOLIO_DAILY_FILE, parse_dates=["Date"]).sort_values("Date")
event_metrics = load_csv(EVENT_METRICS_FILE).set_index("Model")

symbols = sorted(prices["Symbol"].unique())
latest_year = int(selections["Formation_Year"].max())
latest_selections = selections.loc[selections["Formation_Year"].eq(latest_year)].sort_values("Rank")
final_model_row = volatility_metrics.loc[
    volatility_metrics["Model"].ne("Persistence_21D_Volatility")
].iloc[0]
baseline_model_row = volatility_metrics.loc[
    volatility_metrics["Model"].eq("Persistence_21D_Volatility")
].iloc[0]
portfolio = portfolio_metrics.loc["Portfolio_Net_25bps"]
benchmark_result = portfolio_metrics.loc["NIFTY50_PR"]
event_model = event_metrics.loc["Compact_Logistic"]


def fmt_pct(value, digits=1):
    return "N/A" if pd.isna(value) else f"{value * 100:.{digits}f}%"


def layout_card(title, value, note):
    return html.Div([
        html.Div(title, className="card-label"),
        html.Div(value, className="card-value"),
        html.Div(note, className="card-note"),
    ], className="metric-card")


def styled_figure(fig, height=330):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=42, r=16, t=38, b=40),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Segoe UI, Arial, sans-serif", color=COLORS["navy"]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=COLORS["grid"], automargin=True)
    return fig


def empty_figure(message):
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return styled_figure(fig)


def portfolio_figure():
    fig = go.Figure()
    for column, label, color in [
        ("Net_Return_25bps", "Portfolio · net 25 bps", COLORS["blue"]),
        ("PR_Return", "NIFTY 50 PR", COLORS["teal"]),
        ("TRI_Return", "NIFTY 50 TRI", COLORS["orange"]),
    ]:
        values = 100 * (1 + portfolio_daily[column]).cumprod()
        fig.add_trace(go.Scatter(
            x=portfolio_daily["Date"], y=values, name=label,
            line={"color": color, "width": 2.4},
        ))
    fig.update_layout(yaxis_title="Value of 100 invested", hovermode="x unified")
    return styled_figure(fig, 360)


app = Dash(
    __name__, title="NiftyVisionAI Research Dashboard",
    assets_folder=str(Path(__file__).resolve().parent / "assets"),
    assets_ignore=r"^style\.css$",
)
app.layout = html.Div([
    html.Header([
        html.Div([
            html.Div("NIFTYVISION AI  /  CAPSTONE RESEARCH", className="eyebrow"),
            html.H1(["Understanding risk.", html.Br(), "Researching opportunity."]),
            html.P("An evidence-led study of NIFTY 50 stocks, portfolio selection and machine learning."),
        ]),
        html.Div([
            html.Div("RESEARCH WINDOW", className="hero-label"),
            html.Strong("2000 — 2021"),
            html.P("Historical data · not a live feed"),
        ], className="hero-stat"),
    ], className="topbar"),

    html.Div([
        html.Span("01  Portfolio"),
        html.Span("02  Stock explorer"),
        html.Span("03  Risk indicators"),
        html.Span("04  Machine learning"),
    ], className="section-nav"),

    html.Div([
        layout_card("Strongest risk indicator", "ATR / price", f"Test rank correlation with future volatility: {associations.loc['ATR_14_Pct', 'Test_Spearman_with_Future_Volatility']:.3f}"),
        layout_card("Historical portfolio CAGR", fmt_pct(portfolio["CAGR"], 2), "2014–2021 · after modeled 25 bps costs"),
        layout_card("Volatility forecast MAE", f"{final_model_row['MAE_Annualized_Volatility']:.3f}", "Ridge · annualized volatility units"),
        layout_card("Large-move risk lift", f"{event_model['Top_10Pct_Lift']:.2f}×", "Event rate in top-ranked test decile"),
    ], className="kpi-grid overview-kpis"),

    html.Div([
        html.Div("01 / THE PORTFOLIO", className="section-kicker"),
        html.H2("A transparent strategy, tested through time"),
        html.P("Each year, select ten eligible historical index members by prior three-year Sharpe ratio and rebalance equally."),
    ], className="section-heading"),
    html.Div([
        html.Section([
            html.H2("Portfolio vs NIFTY 50"),
            dcc.Graph(figure=portfolio_figure(), config={"displaylogo": False}),
            html.P("Growth includes modeled 25 bps one-way turnover costs. TRI includes dividends; the portfolio and PR do not.", className="caption"),
        ], className="panel wide"),
        html.Section([
            html.H2("The result in context"),
            html.Div([
                html.Div([html.Span("Portfolio total return"), html.Strong(fmt_pct(portfolio["Total_Return"]))], className="result-row"),
                html.Div([html.Span("NIFTY 50 PR total return"), html.Strong(fmt_pct(benchmark_result["Total_Return"]))], className="result-row"),
                html.Div([html.Span("Portfolio max drawdown"), html.Strong(fmt_pct(portfolio["Max_Drawdown"]))], className="result-row"),
                html.Div([html.Span("Portfolio volatility"), html.Strong(fmt_pct(portfolio["Annualized_Volatility"]))], className="result-row"),
            ]),
            html.P("2014-01-02 to 2021-04-30. These are historical results, not expected future returns.", className="callout"),
            html.P("Membership and ticker transitions are reconstructed and qualified; missing holding returns are treated as zero.", className="caption"),
        ], className="panel"),
    ], className="chart-grid"),

    html.Div([
        html.Div("02 / STOCK EXPLORER", className="section-kicker"),
        html.H2("Explore the stocks behind the strategy"),
        html.P("Choose a historical symbol and window to explore price performance and risk."),
    ], className="section-heading"),
    html.Div([
        html.Div([
            html.Label("Stock symbol"),
            dcc.Dropdown(
                id="stock-symbol",
                options=[{"label": s, "value": s} for s in symbols],
                value="RELIANCE" if "RELIANCE" in symbols else symbols[0],
                clearable=False,
            ),
        ], className="filter"),
        html.Div([
            html.Label("History window"),
            dcc.Dropdown(
                id="history-years",
                options=[{"label": label, "value": years} for label, years in [
                    ("Last 1 year", 1), ("Last 3 years", 3), ("Last 5 years", 5), ("Last decade", 10)
                ]],
                value=10,
                clearable=False,
            ),
        ], className="filter"),
        html.Div("Returns use split/bonus-adjusted prices; dividends are not included.", className="filter-note"),
    ], className="filterbar"),

    html.Div(id="stock-kpis", className="kpi-grid"),

    html.Div([
        html.Section([html.H2("Selected stock vs NIFTY 50"), dcc.Graph(id="growth-chart", config={"displaylogo": False})], className="panel wide"),
        html.Section([html.H2("Rolling 21-session volatility"), dcc.Graph(id="volatility-chart", config={"displaylogo": False})], className="panel"),
    ], className="chart-grid"),

    html.Div([
        html.Div("03 / MACHINE LEARNING", className="section-kicker"),
        html.H2("Forecasting risk, not direction"),
        html.P("The 21-session forecast and five-session event classifier answer different risk questions."),
    ], className="section-heading"),
    html.Div([
        html.Div([
            html.Strong("21-session volatility"),
            html.P(f"Ridge test MAE {final_model_row['MAE_Annualized_Volatility']:.3f} versus {baseline_model_row['MAE_Annualized_Volatility']:.3f} for trailing volatility. Models were selected using earlier validation data."),
        ], className="insight-card"),
        html.Div([
            html.Strong("5-session large-move risk"),
            html.P(f"Logistic test average precision {event_model['Average_Precision']:.3f} versus event prevalence {fmt_pct(event_model['Event_Rate'], 1)}. Scores rank risk; they are not calibrated probabilities."),
        ], className="insight-card"),
        html.Div([
            html.Strong("Read the regime"),
            html.P("The volatility test includes the 2020 shock. Indicators are predictive associations, not proof of cause or future market performance."),
        ], className="insight-card"),
    ], className="insight-grid"),
    html.Div([
        html.Section([html.H2("Volatility forecast: observed vs model"), dcc.Graph(id="forecast-chart", config={"displaylogo": False}), html.P("Forecast observations are from the held-out 2020–April 2021 test period.", className="caption")], className="panel wide"),
        html.Section([html.H2("Indicator importance"), dcc.Graph(id="importance-chart", figure=styled_figure(go.Figure([
            go.Bar(
                x=importance["MAE_Increase_When_Permuted"],
                y=importance["Indicator"].replace(INDICATOR_LABELS),
                orientation="h",
                marker_color=COLORS["purple"],
                hovertemplate="%{y}<br>MAE increase: %{x:.4f}<extra></extra>",
            )
        ]).update_layout(yaxis={"categoryorder": "total ascending"}), 330), config={"displaylogo": False}), html.P("Increase in held-out MAE after shuffling each input; larger values indicate more predictive contribution in this fitted model.", className="caption")], className="panel"),
    ], className="chart-grid"),

    html.Section([
        html.Div([
            html.H2(f"Historical candidate portfolio ({latest_year})"),
            html.P("Top ten point-in-time NIFTY 50 constituents ranked by prior three-year Sharpe; equal weights."),
        ]),
        dash_table.DataTable(
            data=latest_selections[["Rank", "Company", "Lookback_Sharpe_Zero_RF", "Lookback_Volatility", "Initial_Weight"]].to_dict("records"),
            columns=[
                {"name": "Rank", "id": "Rank"},
                {"name": "Company", "id": "Company"},
                {"name": "Prior 3Y Sharpe", "id": "Lookback_Sharpe_Zero_RF", "type": "numeric", "format": {"specifier": ".2f"}},
                {"name": "Prior 3Y annual vol", "id": "Lookback_Volatility", "type": "numeric", "format": {"specifier": ".1%"}},
                {"name": "Target weight", "id": "Initial_Weight", "type": "numeric", "format": {"specifier": ".0%"}},
            ],
            style_table={"overflowX": "auto"},
            style_cell={"padding": "9px 12px", "fontFamily": "Segoe UI, Arial", "textAlign": "left", "border": f"1px solid {COLORS['grid']}"},
            style_header={"backgroundColor": "#F3F6FA", "fontWeight": "700"},
        ),
    ], className="panel holdings"),

    html.Footer([
        html.P(f"Volatility model: {final_model_row['Model']} • held-out MAE {final_model_row['MAE_Annualized_Volatility']:.3f} annualized-volatility units."),
        html.P("Historical research only · Data end 30 April 2021 · Price series exclude dividends · Not investment advice."),
    ], className="footer"),
], className="page")


@app.callback(
    Output("stock-kpis", "children"),
    Output("growth-chart", "figure"),
    Output("volatility-chart", "figure"),
    Output("forecast-chart", "figure"),
    Input("stock-symbol", "value"),
    Input("history-years", "value"),
)
def update_stock_view(symbol, years):
    stock = prices.loc[prices["Symbol"].eq(symbol)].copy()
    if stock.empty:
        blank = empty_figure("No observations for this symbol")
        return [], blank, blank, blank

    end_date = stock["Date"].max()
    start_date = end_date - pd.DateOffset(years=int(years))
    period = stock.loc[stock["Date"].between(start_date, end_date)].copy()
    if period.empty:
        blank = empty_figure("No observations in this period")
        return [], blank, blank, blank

    returns = period["Daily_Return"].iloc[1:].dropna()
    total_return = period["Close"].iloc[-1] / period["Close"].iloc[0] - 1
    years_elapsed = max((period["Date"].iloc[-1] - period["Date"].iloc[0]).days / 365.25, 1 / 252)
    cagr = (1 + total_return) ** (1 / years_elapsed) - 1 if total_return > -1 else np.nan
    annual_vol = returns.std(ddof=1) * np.sqrt(252) if len(returns) > 1 else np.nan
    drawdown = (period["Close"] / period["Close"].cummax() - 1).min()

    kpis = [
        layout_card("Adjusted price return", fmt_pct(total_return), f"{period['Date'].min().date()} to {period['Date'].max().date()}"),
        layout_card("Annualized CAGR", fmt_pct(cagr), "Price return; dividends excluded"),
        layout_card("Annualized volatility", fmt_pct(annual_vol), "Daily close returns × √252"),
        layout_card("Maximum drawdown", fmt_pct(drawdown), "Within selected history window"),
    ]

    growth = go.Figure()
    bm = benchmark.loc[benchmark["Date"].between(period["Date"].min(), period["Date"].max())].sort_values("Date").copy()
    aligned = period.merge(bm, on="Date", how="inner").sort_values("Date")
    if not aligned.empty:
        plot_prices = aligned
        plot_benchmark = aligned
        title = "Growth of 100 from the first shared trading date"
    else:
        plot_prices = period
        plot_benchmark = bm.iloc[0:0]
        title = "Stock growth of 100; no overlapping benchmark data"
    growth.add_trace(go.Scatter(x=plot_prices["Date"], y=100 * plot_prices["Close"] / plot_prices["Close"].iloc[0], name=symbol, line={"color": COLORS["blue"], "width": 2.5}))
    for col, label, color in [("NIFTY50_PR", "NIFTY 50 PR", COLORS["teal"]), ("Total Returns Index", "NIFTY 50 TRI", COLORS["orange"])]:
        if col in plot_benchmark and not plot_benchmark.empty:
            values = pd.to_numeric(plot_benchmark[col], errors="coerce")
            if pd.notna(values.iloc[0]) and values.iloc[0] > 0:
                growth.add_trace(go.Scatter(x=plot_benchmark["Date"], y=100 * values / values.iloc[0], name=label, line={"color": color, "width": 1.8}))
    growth.update_layout(title=title, yaxis_title="Index value")

    vol_fig = go.Figure()
    vol_fig.add_trace(go.Scatter(x=period["Date"], y=period["Volatility_21D_Annualized"], name="21-session realized volatility", line={"color": COLORS["purple"]}))
    vol_fig.update_layout(title=f"{symbol} rolling risk", yaxis_title="Annualized volatility")

    forecast_rows = volatility_predictions.loc[
        volatility_predictions["Symbol"].eq(symbol)
        & volatility_predictions["Date"].between(start_date, end_date)
    ].sort_values("Date")
    forecast = go.Figure()
    if forecast_rows.empty:
        forecast = empty_figure("No held-out forecast rows for this symbol and window")
    else:
        pred_col = next(c for c in forecast_rows.columns if c.endswith("_Forecast"))
        forecast.add_trace(go.Scatter(x=forecast_rows["Date"], y=forecast_rows["Observed_Future_Realized_Volatility_21D_Annualized"], name="Observed next 21 sessions", line={"color": COLORS["navy"], "width": 1.7}))
        forecast.add_trace(go.Scatter(x=forecast_rows["Date"], y=forecast_rows[pred_col], name="Model forecast", line={"color": COLORS["red"], "width": 1.8, "dash": "dot"}))
        forecast.update_layout(title="Next 21-session realized volatility", yaxis_title="Annualized volatility")

    return kpis, styled_figure(growth, 390), styled_figure(vol_fig, 330), styled_figure(forecast, 330)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8052, debug=False)
