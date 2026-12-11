from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from dash import Dash, Input, Output, State, dcc, html


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

SUMMARY_FILE = DATA_DIR / "portfolio_backtest_full_period_summary.csv"
ANNUAL_FILE = DATA_DIR / "portfolio_backtest_annual_performance.csv"
SELECTIONS_FILE = DATA_DIR / "annual_portfolio_selections_2015_2021.csv"
BENCHMARK_FILE = DATA_DIR / "portfolio_vs_nifty50_benchmark_comparison.csv"
DAILY_FILE = DATA_DIR / "portfolio_vs_nifty50_daily_returns.csv"


# ============================================================
# LOAD DATA
# ============================================================

def load_csv(path):
    """Load a CSV file safely."""
    if not path.exists():
        print(f"[WARNING] File not found: {path}")
        return pd.DataFrame()

    try:
        df = pd.read_csv(path)
        print(f"[LOADED] {path.name}: {df.shape}")
        return df
    except Exception as exc:
        print(f"[ERROR] Could not load {path.name}: {exc}")
        return pd.DataFrame()


summary_df = load_csv(SUMMARY_FILE)
annual_df = load_csv(ANNUAL_FILE)
selections_df = load_csv(SELECTIONS_FILE)
benchmark_df = load_csv(BENCHMARK_FILE)
daily_df = load_csv(DAILY_FILE)


# ============================================================
# DATA PREPARATION
# ============================================================

def find_column(df, possible_names):
    """Find a column using case-insensitive matching."""
    if df.empty:
        return None

    column_map = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for name in possible_names:
        match = column_map.get(name.strip().lower())
        if match is not None:
            return match

    return None


def parse_date_column(df, possible_names):
    """Find and convert a date column."""
    column = find_column(df, possible_names)

    if column is None:
        return df, None

    df = df.copy()
    df[column] = pd.to_datetime(df[column], errors="coerce")
    df = df.dropna(subset=[column])

    return df, column


# Prepare daily returns
daily_df, daily_date_col = parse_date_column(
    daily_df,
    ["Date", "date", "Trading_Date", "Timestamp"]
)

if not daily_df.empty and daily_date_col:
    daily_df = daily_df.sort_values(daily_date_col)

    daily_df = daily_df.drop_duplicates(
        subset=[daily_date_col],
        keep="last"
    )


# Prepare annual performance
annual_year_col = find_column(
    annual_df,
    ["Year", "year", "Calendar_Year"]
)

annual_return_col = find_column(
    annual_df,
    ["Total_Return", "Annual_Return", "Portfolio_Return", "Return"]
)


# Prepare benchmark comparison
benchmark_name_col = find_column(
    benchmark_df,
    ["Benchmark", "Name", "Strategy", "Portfolio"]
)

benchmark_return_col = find_column(
    benchmark_df,
    ["Total_Return", "Return", "Cumulative_Return"]
)


# ============================================================
# FORMAT HELPERS
# ============================================================

def format_percent(value, decimals=2):
    try:
        value = float(value)

        if abs(value) <= 1.5:
            value *= 100

        return f"{value:.{decimals}f}%"

    except (TypeError, ValueError):
        return "N/A"


def format_number(value, decimals=2):
    try:
        return f"{float(value):,.{decimals}f}"
    except (TypeError, ValueError):
        return "N/A"


def format_date(value):
    try:
        return pd.to_datetime(value).strftime("%d %b %Y")
    except Exception:
        return "N/A"


def get_summary_value(possible_names):
    if summary_df.empty:
        return None

    column = find_column(summary_df, possible_names)

    if column is None:
        return None

    return summary_df.iloc[0][column]


def get_date_bounds():
    if daily_df.empty or daily_date_col is None:
        return None, None

    return (
        daily_df[daily_date_col].min().date(),
        daily_df[daily_date_col].max().date()
    )


# ============================================================
# CHART THEME
# ============================================================

CHART_TEMPLATE = "plotly_dark"

CHART_LAYOUT = {
    "template": CHART_TEMPLATE,
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {
        "family": "Inter, Segoe UI, sans-serif",
        "color": "#AAB7C8",
        "size": 12,
    },
    "margin": {
        "l": 35,
        "r": 20,
        "t": 25,
        "b": 35,
    },
    "xaxis": {
        "gridcolor": "rgba(148,163,184,0.08)",
        "zerolinecolor": "rgba(148,163,184,0.12)",
    },
    "yaxis": {
        "gridcolor": "rgba(148,163,184,0.08)",
        "zerolinecolor": "rgba(148,163,184,0.12)",
    },
    "legend": {
        "orientation": "h",
        "y": -0.2,
    },
}


def apply_chart_layout(fig, title=None):
    fig.update_layout(**CHART_LAYOUT)

    if title:
        fig.update_layout(title=title)

    return fig


# ============================================================
# CHART BUILDERS
# ============================================================

def build_growth_chart(filtered_daily):
    fig = go.Figure()

    if filtered_daily.empty or daily_date_col is None:
        fig.add_annotation(
            text="Daily return data is unavailable",
            showarrow=False,
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
        )
        return apply_chart_layout(fig)

    portfolio_col = find_column(
        filtered_daily,
        ["Portfolio_Daily_Return", "Portfolio_Return", "Daily_Return"]
    )

    nifty_pr_col = find_column(
        filtered_daily,
        [
            "NIFTY50_PR_Daily_Return",
            "NIFTY50_Daily_Return",
            "Nifty50_Daily_Return",
        ]
    )

    nifty_tri_col = find_column(
        filtered_daily,
        [
            "NIFTY50_TRI_Daily_Return",
            "NIFTY50_TRI_Return",
            "Nifty50_TRI_Daily_Return",
        ]
    )

    if portfolio_col is None:
        fig.add_annotation(
            text="Portfolio daily return column not found",
            showarrow=False,
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
        )
        return apply_chart_layout(fig)

    data = filtered_daily.copy()

    for column in [portfolio_col, nifty_pr_col, nifty_tri_col]:
        if column is not None:
            data[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            ).fillna(0)

    # Convert daily returns to growth of ₹1.
    portfolio_growth = (1 + data[portfolio_col]).cumprod()

    fig.add_trace(
        go.Scatter(
            x=data[daily_date_col],
            y=portfolio_growth,
            name="NiftyVisionAI Portfolio",
            mode="lines",
            line={
                "color": "#34D399",
                "width": 2.8,
            },
            fill="tozeroy",
            fillcolor="rgba(52,211,153,0.06)",
        )
    )

    if nifty_pr_col is not None:
        nifty_pr_growth = (1 + data[nifty_pr_col]).cumprod()

        fig.add_trace(
            go.Scatter(
                x=data[daily_date_col],
                y=nifty_pr_growth,
                name="NIFTY 50 Price",
                mode="lines",
                line={
                    "color": "#60A5FA",
                    "width": 1.8,
                },
            )
        )

    if nifty_tri_col is not None:
        nifty_tri_growth = (1 + data[nifty_tri_col]).cumprod()

        fig.add_trace(
            go.Scatter(
                x=data[daily_date_col],
                y=nifty_tri_growth,
                name="NIFTY 50 TRI",
                mode="lines",
                line={
                    "color": "#FBBF24",
                    "width": 1.8,
            },
        )
        )

    fig.update_yaxes(title="Growth of ₹1")
    fig.update_xaxes(title=None)

    return apply_chart_layout(fig)


def build_annual_chart():
    fig = go.Figure()

    if annual_df.empty or annual_year_col is None or annual_return_col is None:
        fig.add_annotation(
            text="Annual performance data is unavailable",
            showarrow=False,
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
        )
        return apply_chart_layout(fig)

    data = annual_df.copy()

    data[annual_return_col] = pd.to_numeric(
        data[annual_return_col],
        errors="coerce"
    )

    data = data.dropna(subset=[annual_return_col])

    if data.empty:
        return apply_chart_layout(fig)

    values = data[annual_return_col]

    # If values look like decimal returns, convert to percentages.
    if values.abs().max() <= 1.5:
        values = values * 100

    fig.add_trace(
        go.Bar(
            x=data[annual_year_col].astype(str),
            y=values,
            marker={
                "color": [
                    "#34D399" if value >= 0 else "#F87171"
                    for value in values
                ],
                "line": {
                    "width": 0,
                },
            },
            name="Annual Return",
        )
    )

    fig.update_yaxes(title="Annual Return (%)")
    fig.update_xaxes(title="Year")

    return apply_chart_layout(fig)


def build_drawdown_chart(filtered_daily):
    fig = go.Figure()

    portfolio_col = find_column(
        filtered_daily,
        ["Portfolio_Daily_Return", "Portfolio_Return", "Daily_Return"]
    )

    if filtered_daily.empty or portfolio_col is None:
        fig.add_annotation(
            text="Drawdown data is unavailable",
            showarrow=False,
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
        )
        return apply_chart_layout(fig)

    data = filtered_daily.copy()

    data[portfolio_col] = pd.to_numeric(
        data[portfolio_col],
        errors="coerce"
    ).fillna(0)

    growth = (1 + data[portfolio_col]).cumprod()
    running_peak = growth.cummax()
    drawdown = (growth / running_peak) - 1

    fig.add_trace(
        go.Scatter(
            x=data[daily_date_col],
            y=drawdown * 100,
            name="Drawdown",
            mode="lines",
            line={
                "color": "#F87171",
                "width": 2,
            },
            fill="tozeroy",
            fillcolor="rgba(248,113,113,0.10)",
        )
    )

    fig.update_yaxes(title="Drawdown (%)")
    fig.update_xaxes(title=None)

    return apply_chart_layout(fig)


# ============================================================
# UI HELPERS
# ============================================================

def make_card(label, value, note="", accent="green"):
    return html.Div(
        className=f"kpi-card accent-{accent}",
        children=[
            html.Div(label, className="kpi-label"),
            html.Div(value, className="kpi-value"),
            html.Div(note, className="kpi-note"),
        ],
    )


def make_panel(title, subtitle, content, class_name=""):
    return html.Div(
        className=f"panel {class_name}",
        children=[
            html.Div(
                className="panel-heading",
                children=[
                    html.Div(title, className="panel-title"),
                    html.Div(subtitle, className="panel-subtitle"),
                ],
            ),
            content,
        ],
    )


def make_table(df, max_rows=12):
    if df.empty:
        return html.Div(
            "No data available for this table.",
            className="empty-state"
        )

    display_df = df.head(max_rows).copy()

    return html.Div(
        className="table-wrap",
        children=[
            html.Table(
                className="data-table",
                children=[
                    html.Thead(
                        html.Tr(
                            [
                                html.Th(str(column))
                                for column in display_df.columns
                            ]
                        )
                    ),
                    html.Tbody(
                        [
                            html.Tr(
                                [
                                    html.Td(str(value))
                                    for value in row
                                ]
                            )
                            for row in display_df.itertuples(
                                index=False,
                                name=None
                            )
                        ]
                    ),
                ],
            )
        ],
    )


def filter_daily_data(start_date, end_date):
    if daily_df.empty or daily_date_col is None:
        return pd.DataFrame()

    data = daily_df.copy()

    if start_date:
        data = data[
            data[daily_date_col] >= pd.to_datetime(start_date)
        ]

    if end_date:
        data = data[
            data[daily_date_col] <= pd.to_datetime(end_date)
        ]

    return data


# ============================================================
# PAGE CONTENT
# ============================================================

def overview_page(filtered_daily):
    total_return = get_summary_value(
        ["Total_Return", "Total_Return_Percent", "Portfolio_Total_Return"]
    )

    cagr = get_summary_value(
        ["CAGR", "Compound_Annual_Growth_Rate"]
    )

    volatility = get_summary_value(
        ["Annualized_Volatility", "Volatility"]
    )

    sharpe = get_summary_value(
        ["Sharpe_Ratio", "Sharpe"]
    )

    max_drawdown = get_summary_value(
        ["Max_Drawdown", "Maximum_Drawdown"]
    )

    start_date = get_summary_value(["Start_Date"])
    end_date = get_summary_value(["End_Date"])

    cards = html.Div(
        className="kpi-grid",
        children=[
            make_card(
                "TOTAL RETURN",
                format_percent(total_return),
                "Full backtest period",
                "green",
            ),
            make_card(
                "CAGR",
                format_percent(cagr),
                "Annualized growth",
                "blue",
            ),
            make_card(
                "SHARPE RATIO",
                format_number(sharpe),
                "Risk-adjusted return",
                "purple",
            ),
            make_card(
                "MAX DRAWDOWN",
                format_percent(max_drawdown),
                "Largest peak-to-trough decline",
                "red",
            ),
        ],
    )

    date_note = (
        f"{format_date(start_date)} — {format_date(end_date)}"
        if start_date is not None and end_date is not None
        else "Historical backtest"
    )

    return html.Div(
        className="page-content",
        children=[
            html.Div(
                className="page-heading",
                children=[
                    html.Div(
                        [
                            html.Div("Portfolio overview", className="page-title"),
                            html.Div(
                                "A clean view of strategy performance and risk.",
                                className="page-description",
                            ),
                        ]
                    ),
                    html.Div(date_note, className="period-pill"),
                ],
            ),
            cards,
            html.Div(
                className="content-grid",
                children=[
                    make_panel(
                        "Portfolio growth",
                        "Growth of ₹1 compared with NIFTY 50 benchmarks",
                        dcc.Graph(
                            figure=build_growth_chart(filtered_daily),
                            config={"displayModeBar": False},
                            className="chart",
                        ),
                        "panel-large",
                    ),
                    make_panel(
                        "Annual returns",
                        "Year-by-year strategy performance",
                        dcc.Graph(
                            figure=build_annual_chart(),
                            config={"displayModeBar": False},
                            className="chart",
                        ),
                    ),
                ],
            ),
            html.Div(
                className="content-grid",
                children=[
                    make_panel(
                        "Drawdown profile",
                        "Peak-to-trough decline over time",
                        dcc.Graph(
                            figure=build_drawdown_chart(filtered_daily),
                            config={"displayModeBar": False},
                            className="chart",
                        ),
                        "panel-large",
                    ),
                    make_panel(
                        "Backtest information",
                        "Dataset and strategy overview",
                        html.Div(
                            className="info-list",
                            children=[
                                html.Div(
                                    [
                                        html.Span("Daily observations"),
                                        html.Strong(
                                            format_number(len(filtered_daily), 0)
                                        ),
                                    ]
                                ),
                                html.Div(
                                    [
                                        html.Span("Annual records"),
                                        html.Strong(
                                            format_number(len(annual_df), 0)
                                        ),
                                    ]
                                ),
                                html.Div(
                                    [
                                        html.Span("Selection records"),
                                        html.Strong(
                                            format_number(len(selections_df), 0)
                                        ),
                                    ]
                                ),
                                html.Div(
                                    [
                                        html.Span("Annualized volatility"),
                                        html.Strong(
                                            format_percent(volatility)
                                        ),
                                    ]
                                ),
                            ],
                        ),
                    ),
                ],
            ),
        ],
    )


def performance_page():
    return html.Div(
        className="page-content",
        children=[
            html.Div(
                className="page-heading",
                children=[
                    html.Div("Performance", className="page-title"),
                    html.Div(
                        "Annual results from the portfolio backtest.",
                        className="page-description",
                    ),
                ],
            ),
            make_panel(
                "Annual performance",
                "Returns by year",
                dcc.Graph(
                    figure=build_annual_chart(),
                    config={"displayModeBar": False},
                    className="chart",
                ),
            ),
            make_panel(
                "Annual performance records",
                "Source data",
                make_table(annual_df),
            ),
        ],
    )


def risk_page(filtered_daily):
    return html.Div(
        className="page-content",
        children=[
            html.Div(
                className="page-heading",
                children=[
                    html.Div("Risk analysis", className="page-title"),
                    html.Div(
                        "Understand volatility and downside risk.",
                        className="page-description",
                    ),
                ],
            ),
            make_panel(
                "Portfolio drawdown",
                "Drawdown calculated from daily portfolio returns",
                dcc.Graph(
                    figure=build_drawdown_chart(filtered_daily),
                    config={"displayModeBar": False},
                    className="chart",
                ),
            ),
        ],
    )


def holdings_page():
    return html.Div(
        className="page-content",
        children=[
            html.Div(
                className="page-heading",
                children=[
                    html.Div("Portfolio holdings", className="page-title"),
                    html.Div(
                        "Annual portfolio selections from the strategy.",
                        className="page-description",
                    ),
                ],
            ),
            make_panel(
                "Portfolio selections",
                "Stock selections by year",
                make_table(selections_df, max_rows=30),
            ),
        ],
    )


def benchmark_page():
    return html.Div(
        className="page-content",
        children=[
            html.Div(
                className="page-heading",
                children=[
                    html.Div("Benchmark comparison", className="page-title"),
                    html.Div(
                        "Compare strategy results with benchmark indices.",
                        className="page-description",
                    ),
                ],
            ),
            make_panel(
                "Benchmark comparison data",
                "Portfolio and NIFTY 50 results",
                make_table(benchmark_df, max_rows=30),
            ),
        ],
    )


# ============================================================
# DASH APP
# ============================================================

app = Dash(
    __name__,
    title="NiftyVisionAI",
    suppress_callback_exceptions=True,
)

app.layout = html.Div(
    className="app-shell",
    children=[
        dcc.Store(id="active-page", data="overview"),

        html.Aside(
            className="sidebar",
            children=[
                html.Div(
                    className="brand",
                    children=[
                        html.Div("NV", className="brand-mark"),
                        html.Div(
                            [
                                html.Div("NiftyVision", className="brand-name"),
                                html.Div("AI PORTFOLIO LAB", className="brand-caption"),
                            ]
                        ),
                    ],
                ),

                html.Div("WORKSPACE", className="nav-label"),

                html.Button(
                    "Overview",
                    id="nav-overview",
                    className="nav-button active",
                    n_clicks=0,
                ),
                html.Button(
                    "Performance",
                    id="nav-performance",
                    className="nav-button",
                    n_clicks=0,
                ),
                html.Button(
                    "Risk analysis",
                    id="nav-risk",
                    className="nav-button",
                    n_clicks=0,
                ),
                html.Button(
                    "Holdings",
                    id="nav-holdings",
                    className="nav-button",
                    n_clicks=0,
                ),
                html.Button(
                    "Benchmark",
                    id="nav-benchmark",
                    className="nav-button",
                    n_clicks=0,
                ),

                html.Div(className="sidebar-spacer"),

                html.Div(
                    className="sidebar-footer",
                    children=[
                        html.Div(className="status-dot"),
                        html.Span("Historical backtest"),
                        html.Div("2015 — 2021", className="sidebar-period"),
                    ],
                ),
            ],
        ),

        html.Main(
            className="main-area",
            children=[
                html.Header(
                    className="topbar",
                    children=[
                        html.Div(
                            [
                                html.Div("MARKET INTELLIGENCE", className="topbar-eyebrow"),
                                html.Div(
                                    "NiftyVisionAI Dashboard",
                                    className="topbar-title",
                                ),
                            ]
                        ),
                        html.Div(
                            className="topbar-right",
                            children=[
                                html.Div(
                                    "BACKTEST MODE",
                                    className="mode-pill",
                                ),
                                html.Div(
                                    className="user-avatar",
                                    children="NV",
                                ),
                            ],
                        ),
                    ],
                ),

                html.Div(
                    className="filter-bar",
                    children=[
                        html.Div(
                            [
                                html.Div("Date range", className="filter-label"),
                                dcc.DatePickerRange(
                                    id="date-range",
                                    min_date_allowed=get_date_bounds()[0],
                                    max_date_allowed=get_date_bounds()[1],
                                    start_date=get_date_bounds()[0],
                                    end_date=get_date_bounds()[1],
                                    display_format="DD MMM YYYY",
                                    className="date-picker",
                                ),
                            ]
                        ),
                        html.Div(
                            "Historical data • Not live market data",
                            className="data-status",
                        ),
                    ],
                ),

                html.Div(
                    id="page-content",
                    children=overview_page(daily_df),
                ),
            ],
        ),
    ],
)


# ============================================================
# NAVIGATION + DATE FILTER CALLBACK
# ============================================================

@app.callback(
    Output("active-page", "data"),
    Input("nav-overview", "n_clicks"),
    Input("nav-performance", "n_clicks"),
    Input("nav-risk", "n_clicks"),
    Input("nav-holdings", "n_clicks"),
    Input("nav-benchmark", "n_clicks"),
    prevent_initial_call=True,
)
def change_page(*_clicks):
    from dash import ctx

    triggered_id = ctx.triggered_id

    page_map = {
        "nav-overview": "overview",
        "nav-performance": "performance",
        "nav-risk": "risk",
        "nav-holdings": "holdings",
        "nav-benchmark": "benchmark",
    }

    return page_map.get(triggered_id, "overview")


@app.callback(
    Output("page-content", "children"),
    Input("active-page", "data"),
    Input("date-range", "start_date"),
    Input("date-range", "end_date"),
)
def render_page(active_page, start_date, end_date):
    filtered_daily = filter_daily_data(start_date, end_date)

    if active_page == "performance":
        return performance_page()

    if active_page == "risk":
        return risk_page(filtered_daily)

    if active_page == "holdings":
        return holdings_page()

    if active_page == "benchmark":
        return benchmark_page()

    return overview_page(filtered_daily)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    print("\nStarting NiftyVisionAI Dashboard V2...")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Processed data: {DATA_DIR}")
    print("Open: http://127.0.0.1:8051/\n")

    app.run(
        host="127.0.0.1",
        port=8051,
        debug=True,
    )