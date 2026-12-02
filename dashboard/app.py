from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html
from dash import dash_table


# ============================================================
# NIFTYVISION AI — BLOOMBERG-INSPIRED PORTFOLIO DASHBOARD
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

SUMMARY_FILE = DATA_DIR / "portfolio_backtest_full_period_summary.csv"
ANNUAL_FILE = DATA_DIR / "portfolio_backtest_annual_performance.csv"
SELECTIONS_FILE = DATA_DIR / "annual_portfolio_selections_2015_2021.csv"
BENCHMARK_FILE = DATA_DIR / "portfolio_vs_nifty50_benchmark_comparison.csv"
DAILY_FILE = DATA_DIR / "portfolio_vs_nifty50_daily_returns.csv"

# Theme: deep navy, terminal green, sky blue, clean white.
BG = "#06131D"
PANEL = "#0A1D2A"
PANEL_ALT = "#0D2433"
BORDER = "#1C4054"
GREEN = "#31F28A"
SKY = "#36C9FF"
WHITE = "#F2F7FA"
MUTED = "#91AFC0"
RED = "#FF647C"
YELLOW = "#FFD34D"

FONT = "Inter, Segoe UI, Arial, sans-serif"


# ============================================================
# LOAD DATA
# ============================================================

def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required dashboard data file was not found:\n{path}\n"
            "Please confirm Task 2 output CSVs exist in data/processed."
        )
    return pd.read_csv(path)


summary_raw = load_csv(SUMMARY_FILE)
annual_df = load_csv(ANNUAL_FILE)
selections_df = load_csv(SELECTIONS_FILE)
benchmark_summary_raw = load_csv(BENCHMARK_FILE)
daily_df = load_csv(DAILY_FILE)

daily_df["Date"] = pd.to_datetime(daily_df["Date"], errors="coerce")
daily_df = (
    daily_df.dropna(subset=["Date"])
    .sort_values("Date")
    .reset_index(drop=True)
)

annual_df["Year"] = pd.to_numeric(
    annual_df["Year"], errors="coerce"
).astype("Int64")

annual_df = annual_df.dropna(subset=["Year"]).copy()
annual_df["Year"] = annual_df["Year"].astype(int)
annual_df = annual_df.sort_values("Year")

selections_df["Holding_Period"] = pd.to_numeric(
    selections_df["Holding_Period"], errors="coerce"
)

selections_df["Weight"] = pd.to_numeric(
    selections_df["Weight"], errors="coerce"
)


# ============================================================
# PORTFOLIO SUMMARY METRICS
# ============================================================

summary = summary_raw.iloc[0].to_dict()

start_date = pd.to_datetime(
    summary.get("Start_Date", daily_df["Date"].min())
)

end_date = pd.to_datetime(
    summary.get("End_Date", daily_df["Date"].max())
)

total_return = float(summary["Total_Return"])
cagr = float(summary["CAGR"])
annual_vol = float(summary["Annualized_Volatility"])
sharpe = float(summary["Sharpe_Ratio"])
max_drawdown = float(summary["Max_Drawdown"])


# ============================================================
# BENCHMARK SUMMARY DATA
# ============================================================

benchmark_summary = benchmark_summary_raw.copy()

first_col = benchmark_summary.columns[0]

benchmark_summary = benchmark_summary.rename(
    columns={first_col: "Metric"}
)

benchmark_summary["Metric"] = (
    benchmark_summary["Metric"].astype(str).str.strip()
)


def metric_row(name):
    matches = benchmark_summary[
        benchmark_summary["Metric"]
        .str.lower()
        .str.contains(name.lower(), regex=False)
    ]

    if matches.empty:
        return None

    return matches.iloc[0]


# ============================================================
# DAILY GROWTH OF ₹100 AND DRAWDOWN
# ============================================================

growth_df = daily_df.copy()

return_columns = [
    "Portfolio_Daily_Return",
    "NIFTY50_PR_Daily_Return",
    "NIFTY50_TRI_Daily_Return",
]

for col in return_columns:
    growth_df[col] = pd.to_numeric(
        growth_df[col], errors="coerce"
    ).fillna(0.0)


growth_df["Portfolio_Growth"] = (
    100 * (1 + growth_df["Portfolio_Daily_Return"]).cumprod()
)

growth_df["NIFTY50_PR_Growth"] = (
    100 * (1 + growth_df["NIFTY50_PR_Daily_Return"]).cumprod()
)

growth_df["NIFTY50_TRI_Growth"] = (
    100 * (1 + growth_df["NIFTY50_TRI_Daily_Return"]).cumprod()
)

growth_df["Peak"] = growth_df["Portfolio_Growth"].cummax()

growth_df["Drawdown"] = (
    growth_df["Portfolio_Growth"] / growth_df["Peak"] - 1
)


# ============================================================
# PLOTLY CONFIGURATION
# ============================================================

GRAPH_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "scrollZoom": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


def chart_layout(title=None, height=390, y_title=None):
    layout = dict(
        template="plotly_dark",
        height=height,
        autosize=True,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family=FONT,
            color=WHITE,
            size=12,
        ),
        margin=dict(
            l=58,
            r=24,
            t=48 if title else 22,
            b=48,
        ),
        hovermode="x unified",
        xaxis=dict(
            title="",
            showgrid=False,
            zeroline=False,
            color=MUTED,
            linecolor=BORDER,
            tickfont=dict(color=MUTED),
        ),
        yaxis=dict(
            title=y_title or "",
            gridcolor="#173548",
            zerolinecolor=BORDER,
            color=MUTED,
            tickfont=dict(color=MUTED),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color=WHITE, size=11),
        ),
    )

    if title:
        layout["title"] = dict(
            text=title,
            x=0.02,
            xanchor="left",
            font=dict(size=16, color=WHITE),
        )

    return layout


# ============================================================
# GROWTH CHART
# ============================================================

def make_growth_figure(range_value="All"):
    frame = growth_df.copy()

    if range_value != "All":
        try:
            years = int(range_value)

            cutoff = (
                frame["Date"].max()
                - pd.DateOffset(years=years)
            )

            frame = frame[frame["Date"] >= cutoff]

        except (TypeError, ValueError):
            pass

    if frame.empty:
        frame = growth_df.copy()

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=frame["Date"],
            y=frame["Portfolio_Growth"],
            name="Portfolio",
            mode="lines",
            line=dict(
                color=GREEN,
                width=2.8,
            ),
            hovertemplate=(
                "%{x|%d %b %Y}<br>"
                "Portfolio: ₹%{y:.2f}"
                "<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=frame["Date"],
            y=frame["NIFTY50_PR_Growth"],
            name="NIFTY 50 Price Index",
            mode="lines",
            line=dict(
                color=WHITE,
                width=1.7,
            ),
            hovertemplate=(
                "%{x|%d %b %Y}<br>"
                "NIFTY 50 PR: ₹%{y:.2f}"
                "<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=frame["Date"],
            y=frame["NIFTY50_TRI_Growth"],
            name="NIFTY 50 TRI",
            mode="lines",
            line=dict(
                color=SKY,
                width=1.8,
                dash="dash",
            ),
            hovertemplate=(
                "%{x|%d %b %Y}<br>"
                "NIFTY 50 TRI: ₹%{y:.2f}"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        **chart_layout(
            "Growth of ₹100",
            460,
            "Value (₹)",
        )
    )

    fig.update_yaxes(
        tickprefix="₹",
        rangemode="tozero",
    )

    return fig


# ============================================================
# ANNUAL RETURNS CHART
# ============================================================

annual_colors = [
    GREEN if value >= 0 else RED
    for value in annual_df["Total_Return"]
]

annual_fig = go.Figure(
    go.Bar(
        x=annual_df["Year"].astype(str),
        y=annual_df["Total_Return"] * 100,
        marker=dict(
            color=annual_colors,
            line=dict(width=0),
        ),
        text=[
            f"{value:+.1f}%"
            for value in annual_df["Total_Return"] * 100
        ],
        textposition="outside",
        textfont=dict(
            color=WHITE,
            size=10,
        ),
        hovertemplate=(
            "Year %{x}<br>"
            "Return: %{y:.2f}%"
            "<extra></extra>"
        ),
    )
)

annual_fig.update_layout(
    **chart_layout(
        "Annual portfolio returns",
        340,
        "Return (%)",
    ),
    showlegend=False,
    bargap=0.38,
)

annual_fig.update_yaxes(
    ticksuffix="%",
    zeroline=True,
    zerolinecolor=BORDER,
)


# ============================================================
# DRAWDOWN CHART
# ============================================================

drawdown_fig = go.Figure(
    go.Scatter(
        x=growth_df["Date"],
        y=growth_df["Drawdown"] * 100,
        name="Portfolio drawdown",
        mode="lines",
        line=dict(
            color=SKY,
            width=1.8,
        ),
        fill="tozeroy",
        fillcolor="rgba(54,201,255,0.12)",
        hovertemplate=(
            "%{x|%d %b %Y}<br>"
            "Drawdown: %{y:.2f}%"
            "<extra></extra>"
        ),
    )
)

drawdown_fig.update_layout(
    **chart_layout(
        "Portfolio drawdown",
        340,
        "Drawdown (%)",
    ),
    showlegend=False,
)

drawdown_fig.update_yaxes(ticksuffix="%")


# ============================================================
# FORMAT AND UI HELPERS
# ============================================================

def fmt_pct(value, decimals=2):
    return f"{value * 100:,.{decimals}f}%"


def kpi_card(label, value, accent=GREEN, symbol="●"):
    return html.Div(
        className="kpi-card",
        children=[
            html.Div(
                [
                    html.Span(
                        symbol,
                        style={
                            "color": accent,
                            "marginRight": "9px",
                        },
                    ),
                    html.Span(label),
                ],
                className="kpi-label",
            ),
            html.Div(
                value,
                className="kpi-value",
                style={"color": accent},
            ),
        ],
        style={
            "borderBottom": f"2px solid {accent}"
        },
    )


def panel_heading(icon, title, subtitle=None):
    items = [
        html.Div(
            [
                html.Span(icon, className="panel-icon"),
                html.Span(title, className="panel-title"),
            ],
            className="panel-heading",
        )
    ]

    if subtitle:
        items.append(
            html.Div(
                subtitle,
                className="panel-subtitle",
            )
        )

    return items


# ============================================================
# BENCHMARK TABLE
# ============================================================

def make_benchmark_table():
    source = benchmark_summary_raw.copy()

    index_col = source.columns[0]

    source[index_col] = (
        source[index_col].astype(str).str.strip()
    )

    def find_series(*needles):
        for needle in needles:
            rows = source[
                source[index_col]
                .str.lower()
                .str.contains(
                    needle.lower(),
                    regex=False,
                )
            ]

            if not rows.empty:
                return rows.iloc[0]

        return None

    portfolio_row = find_series("Portfolio")

    pr_row = find_series(
        "NIFTY 50 Price Index",
        "NIFTY 50 PR",
    )

    tri_row = find_series("NIFTY 50 TRI")

    def value_from(row, *column_names):
        if row is None:
            return np.nan

        for wanted in column_names:
            for column in source.columns[1:]:
                if str(column).strip().lower() == wanted.lower():
                    return pd.to_numeric(
                        row.get(column),
                        errors="coerce",
                    )

        return np.nan

    metric_specs = [
        (
            "Total Return",
            ("Total Return", "Total return"),
            True,
        ),
        (
            "CAGR",
            ("CAGR",),
            True,
        ),
        (
            "Annualized Volatility",
            ("Annualized Volatility",),
            True,
        ),
        (
            "Sharpe Ratio",
            ("Sharpe Ratio (rf=0)", "Sharpe Ratio"),
            False,
        ),
        (
            "Maximum Drawdown",
            ("Maximum Drawdown",),
            True,
        ),
    ]

    table_rows = []

    for label, columns, is_percent in metric_specs:
        portfolio_value = value_from(
            portfolio_row, *columns
        )

        pr_value = value_from(
            pr_row, *columns
        )

        tri_value = value_from(
            tri_row, *columns
        )

        if is_percent:
            portfolio_display = (
                fmt_pct(portfolio_value)
                if pd.notna(portfolio_value)
                else "—"
            )

            pr_display = (
                fmt_pct(pr_value)
                if pd.notna(pr_value)
                else "—"
            )

            tri_display = (
                fmt_pct(tri_value)
                if pd.notna(tri_value)
                else "—"
            )

        else:
            portfolio_display = (
                f"{portfolio_value:.3f}"
                if pd.notna(portfolio_value)
                else "—"
            )

            pr_display = (
                f"{pr_value:.3f}"
                if pd.notna(pr_value)
                else "—"
            )

            tri_display = (
                f"{tri_value:.3f}"
                if pd.notna(tri_value)
                else "—"
            )

        table_rows.append(
            {
                "Metric": label,
                "Portfolio": portfolio_display,
                "NIFTY 50 PR": pr_display,
                "NIFTY 50 TRI": tri_display,
            }
        )

    return table_rows


benchmark_table_rows = make_benchmark_table()


# ============================================================
# DASH APPLICATION
# ============================================================

app = Dash(
    __name__,
    title="NiftyVision AI | Portfolio Research Terminal",
)


app.layout = html.Div(
    className="app-shell",
    children=[
        # ----------------------------------------------------
        # HEADER
        # ----------------------------------------------------
        html.Header(
            className="topbar",
            children=[
                html.Div(
                    className="brand",
                    children=[
                        html.Div(
                            "▲",
                            className="brand-mark",
                        ),
                        html.Div(
                            [
                                html.Div(
                                    "NiftyVision",
                                    className="brand-name",
                                ),
                                html.Div(
                                    "AI",
                                    className="brand-ai",
                                ),
                            ],
                            className="brand-wordmark",
                        ),
                    ],
                ),

                html.Div(
                    className="terminal-title",
                    children=[
                        html.H1(
                            "Portfolio Research Terminal"
                        ),
                        html.Div(
                            "Strategy Performance · "
                            "Benchmark Analysis · Risk & Returns"
                        ),
                    ],
                ),

                html.Div(
                    className="period-box",
                    children=[
                        html.Div(
                            "BACKTEST PERIOD",
                            className="period-label",
                        ),
                        html.Div(
                            (
                                f"{start_date:%Y-%m-%d} "
                                f"— {end_date:%Y-%m-%d}"
                            ),
                            className="period-value",
                        ),
                    ],
                ),

                html.Div(
                    "●  Backtest Complete",
                    className="status-pill",
                ),
            ],
        ),

        # ----------------------------------------------------
        # NAVIGATION
        # ----------------------------------------------------
        html.Nav(
            className="nav-bar",
            children=[
                html.Div(
                    "▦  Overview",
                    className="nav-item nav-active",
                ),
                html.Div(
                    "▤  Performance",
                    className="nav-item",
                ),
                html.Div(
                    "◇  Risk Analysis",
                    className="nav-item",
                ),
                html.Div(
                    "▤  Holdings",
                    className="nav-item",
                ),
                html.Div(
                    "⌁  Benchmark",
                    className="nav-item",
                ),
            ],
        ),

        # ----------------------------------------------------
        # MAIN DASHBOARD
        # ----------------------------------------------------
        html.Main(
            className="dashboard-main",
            children=[
                # KPI CARDS
                html.Div(
                    className="kpi-grid",
                    children=[
                        kpi_card(
                            "Total Return",
                            fmt_pct(total_return),
                            GREEN,
                            "↗",
                        ),
                        kpi_card(
                            "Calendar CAGR",
                            fmt_pct(cagr),
                            SKY,
                            "▦",
                        ),
                        kpi_card(
                            "Annualized Volatility",
                            fmt_pct(annual_vol),
                            SKY,
                            "∿",
                        ),
                        kpi_card(
                            "Sharpe Ratio",
                            f"{sharpe:.2f}",
                            GREEN,
                            "◎",
                        ),
                        kpi_card(
                            "Maximum Drawdown",
                            fmt_pct(max_drawdown),
                            SKY,
                            "↘",
                        ),
                    ],
                ),

                # MAIN PANELS
                html.Div(
                    className="main-grid",
                    children=[
                        # ----------------------------------------
                        # GROWTH CHART
                        # ----------------------------------------
                        html.Section(
                            className="panel growth-panel",
                            children=[
                                html.Div(
                                    className="panel-topline",
                                    children=[
                                        html.Div(
                                            panel_heading(
                                                "▥",
                                                "Growth of ₹100",
                                                "Portfolio compared with "
                                                "NIFTY 50 benchmarks",
                                            )
                                        ),

                                        dcc.Dropdown(
                                            id="growth-range",
                                            options=[
                                                {
                                                    "label": "Full period",
                                                    "value": "All",
                                                },
                                                {
                                                    "label": "Last 5 years",
                                                    "value": "5",
                                                },
                                                {
                                                    "label": "Last 3 years",
                                                    "value": "3",
                                                },
                                                {
                                                    "label": "Last 1 year",
                                                    "value": "1",
                                                },
                                            ],
                                            value="All",
                                            clearable=False,
                                            className="terminal-dropdown",
                                        ),
                                    ],
                                ),

                                dcc.Graph(
                                    id="growth-chart",
                                    figure=make_growth_figure("All"),
                                    config=GRAPH_CONFIG,
                                    style={
                                        "height": "460px",
                                        "width": "100%",
                                    },
                                ),
                            ],
                        ),

                        # ----------------------------------------
                        # ANNUAL RETURNS
                        # ----------------------------------------
                        html.Section(
                            className="panel annual-panel",
                            children=[
                                html.Div(
                                    panel_heading(
                                        "▦",
                                        "Annual Portfolio Returns",
                                    )
                                ),

                                dcc.Graph(
                                    id="annual-chart",
                                    figure=annual_fig,
                                    config=GRAPH_CONFIG,
                                    style={
                                        "height": "340px",
                                        "width": "100%",
                                    },
                                ),
                            ],
                        ),

                        # ----------------------------------------
                        # DRAWDOWN
                        # ----------------------------------------
                        html.Section(
                            className="panel drawdown-panel",
                            children=[
                                html.Div(
                                    panel_heading(
                                        "◇",
                                        "Portfolio Drawdown",
                                    )
                                ),

                                html.Div(
                                    f"MAX: {fmt_pct(max_drawdown)}",
                                    className="max-drawdown-tag",
                                ),

                                dcc.Graph(
                                    id="drawdown-chart",
                                    figure=drawdown_fig,
                                    config=GRAPH_CONFIG,
                                    style={
                                        "height": "340px",
                                        "width": "100%",
                                    },
                                ),
                            ],
                        ),

                        # ----------------------------------------
                        # RISK INTERPRETATION
                        # ----------------------------------------
                        html.Section(
                            className="panel risk-panel",
                            children=[
                                html.Div(
                                    panel_heading(
                                        "ⓘ",
                                        "Risk Interpretation",
                                    )
                                ),

                                html.P(
                                    "The strategy experienced its "
                                    "largest peak-to-trough decline "
                                    "during the tested period. "
                                    "Drawdown measures historical loss "
                                    "from a previous portfolio peak; "
                                    "it does not predict future losses.",
                                    className="risk-copy",
                                ),

                                html.Div(
                                    className="risk-stat",
                                    children=[
                                        html.Span(
                                            "Maximum Drawdown"
                                        ),
                                        html.Strong(
                                            fmt_pct(max_drawdown)
                                        ),
                                    ],
                                ),

                                html.Div(
                                    "Historical performance is not "
                                    "a guarantee of future results.",
                                    className="risk-footnote",
                                ),
                            ],
                        ),

                        # ----------------------------------------
                        # BENCHMARK TABLE
                        # ----------------------------------------
                        html.Section(
                            className="panel benchmark-panel",
                            children=[
                                html.Div(
                                    panel_heading(
                                        "▥",
                                        "Benchmark Summary",
                                    )
                                ),

                                dash_table.DataTable(
                                    data=benchmark_table_rows,
                                    columns=[
                                        {
                                            "name": "METRIC",
                                            "id": "Metric",
                                        },
                                        {
                                            "name": "PORTFOLIO",
                                            "id": "Portfolio",
                                        },
                                        {
                                            "name": "NIFTY 50 PR",
                                            "id": "NIFTY 50 PR",
                                        },
                                        {
                                            "name": "NIFTY 50 TRI",
                                            "id": "NIFTY 50 TRI",
                                        },
                                    ],
                                    style_table={
                                        "overflowX": "auto"
                                    },
                                    style_header={
                                        "backgroundColor": PANEL_ALT,
                                        "color": MUTED,
                                        "fontWeight": "600",
                                        "fontSize": "11px",
                                        "border": (
                                            f"1px solid {BORDER}"
                                        ),
                                        "padding": "14px",
                                    },
                                    style_cell={
                                        "backgroundColor": PANEL,
                                        "color": WHITE,
                                        "border": (
                                            f"1px solid {BORDER}"
                                        ),
                                        "padding": "14px",
                                        "fontFamily": FONT,
                                        "fontSize": "12px",
                                        "textAlign": "left",
                                        "whiteSpace": "normal",
                                        "minWidth": "120px",
                                    },
                                    style_data_conditional=[
                                        {
                                            "if": {
                                                "column_id": "Portfolio"
                                            },
                                            "color": GREEN,
                                            "fontWeight": "700",
                                        }
                                    ],
                                ),

                                html.P(
                                    "NIFTY 50 Price Index is the "
                                    "primary price-only benchmark. "
                                    "TRI includes dividends and is "
                                    "shown for total-return context; "
                                    "the portfolio price series does "
                                    "not include dividends.",
                                    className="benchmark-note",
                                ),
                            ],
                        ),

                        # ----------------------------------------
                        # ANNUAL HOLDINGS
                        # ----------------------------------------
                        html.Section(
                            className="panel holdings-panel",
                            children=[
                                html.Div(
                                    className="panel-topline",
                                    children=[
                                        html.Div(
                                            panel_heading(
                                                "▤",
                                                "Annual Holdings",
                                                "Equal-weight portfolio "
                                                "constituents by "
                                                "holding year",
                                            )
                                        ),

                                        dcc.Dropdown(
                                            id="holdings-year",
                                            options=[
                                                {
                                                    "label": str(y),
                                                    "value": int(y),
                                                }
                                                for y in sorted(
                                                    selections_df[
                                                        "Holding_Period"
                                                    ]
                                                    .dropna()
                                                    .unique()
                                                )
                                            ],
                                            value=int(
                                                selections_df[
                                                    "Holding_Period"
                                                ]
                                                .dropna()
                                                .max()
                                            ),
                                            clearable=False,
                                            className="terminal-dropdown",
                                        ),
                                    ],
                                ),

                                html.Div(
                                    id="holdings-table-container"
                                ),
                            ],
                        ),
                    ],
                ),

                # FOOTER
                html.Footer(
                    "NiftyVision AI · Historical research dashboard "
                    "· Not investment advice",
                    className="dashboard-footer",
                ),
            ],
        ),
    ],
)


# ============================================================
# CALLBACK: GROWTH CHART DATE RANGE
# ============================================================

@app.callback(
    Output("growth-chart", "figure"),
    Input("growth-range", "value"),
)
def update_growth_chart(range_value):
    return make_growth_figure(range_value)


# ============================================================
# CALLBACK: HOLDINGS TABLE
# ============================================================

@app.callback(
    Output("holdings-table-container", "children"),
    Input("holdings-year", "value"),
)
def update_holdings_table(year):
    frame = selections_df[
        selections_df["Holding_Period"] == year
    ].copy()

    if frame.empty:
        return html.Div(
            "No holdings available for this year.",
            className="empty-state",
        )

    frame = frame.sort_values(
        "Weight",
        ascending=False,
    )

    display = pd.DataFrame(
        {
            "Symbol": frame["Symbol"].astype(str),

            "Weight": frame["Weight"].map(
                lambda x: (
                    f"{x * 100:.1f}%"
                    if pd.notna(x)
                    else "—"
                )
            ),

            "Formation Date": frame[
                "Formation_Date"
            ].astype(str),

            "Historical CAGR": frame["CAGR"].map(
                lambda x: (
                    f"{x * 100:.2f}%"
                    if pd.notna(x)
                    else "—"
                )
            ),

            "Historical Sharpe": frame[
                "Sharpe_Ratio"
            ].map(
                lambda x: (
                    f"{x:.2f}"
                    if pd.notna(x)
                    else "—"
                )
            ),
        }
    )

    return dash_table.DataTable(
        data=display.to_dict("records"),

        columns=[
            {
                "name": column.upper(),
                "id": column,
            }
            for column in display.columns
        ],


        style_table={
            "overflowX": "auto"
        },

        style_header={
            "backgroundColor": PANEL_ALT,
            "color": MUTED,
            "fontWeight": "600",
            "fontSize": "11px",
            "border": f"1px solid {BORDER}",
            "padding": "12px",
        },

        style_cell={
            "backgroundColor": PANEL,
            "color": WHITE,
            "border": f"1px solid {BORDER}",
            "padding": "12px",
            "fontFamily": FONT,
            "fontSize": "12px",
            "textAlign": "left",
        },

        style_data_conditional=[
            {
                "if": {
                    "column_id": "Symbol"
                },
                "color": GREEN,
                "fontWeight": "700",
            },
            {
                "if": {
                    "column_id": "Weight"
                },
                "color": SKY,
                "fontWeight": "600",
            },
        ],
    )


# ============================================================
# RUN DASH APP
# ============================================================

if __name__ == "__main__":
    app.run(
        debug=True,
        host="127.0.0.1",
        port=8050,
    )