from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from dash import Dash, dcc, html, dash_table
from dash import Input, Output, clientside_callback


# ============================================================
# NIFTYVISIONAI - PORTFOLIO STRATEGY REPORT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
PIT_DIR = DATA_DIR / "task2_point_in_time"

# Use the current point-in-time backtest outputs, not legacy full-period files.
SUMMARY_FILE = PIT_DIR / "portfolio_final_performance_metrics.csv"
ANNUAL_FILE = PIT_DIR / "portfolio_annual_performance.csv"
SELECTIONS_FILE = PIT_DIR / "annual_stock_selections.csv"
BENCHMARK_FILE = PIT_DIR / "portfolio_final_performance_metrics.csv"
DAILY_FILE = PIT_DIR / "portfolio_benchmark_comparison_daily.csv"

BLUE = "#2878F0"
TEAL = "#16BFA4"
PURPLE = "#845EF7"
ORANGE = "#FFB020"
RED = "#F06464"

NAVY = "#172B4D"
MUTED = "#66758A"
GRID = "#E8EEF5"
WHITE = "#FFFFFF"

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# DATA LOADING
# ============================================================

def load_csv(path):
    if not path.exists():
        print(f"[WARNING] Missing file: {path}")
        return pd.DataFrame()

    try:
        df = pd.read_csv(path)
        print(f"[LOADED] {path.name}: {df.shape}")
        return df
    except Exception as exc:
        print(f"[ERROR] Could not load {path.name}: {exc}")
        return pd.DataFrame()


summary_all_df = load_csv(SUMMARY_FILE)
# Headline cards use the 25 bps net portfolio series.
summary_df = summary_all_df.loc[
    summary_all_df["Series"].eq("Portfolio_Net_25bps")
].copy() if "Series" in summary_all_df.columns else pd.DataFrame()
annual_df = load_csv(ANNUAL_FILE)
selections_df = load_csv(SELECTIONS_FILE)
benchmark_all_df = load_csv(BENCHMARK_FILE)
benchmark_df = benchmark_all_df.loc[
    benchmark_all_df["Series"].isin(["Portfolio_Net_25bps", "NIFTY50_PR", "NIFTY50_TRI"])
].copy() if "Series" in benchmark_all_df.columns else pd.DataFrame()
benchmark_df = benchmark_df.rename(columns={"Series": "Benchmark"})
daily_df = load_csv(DAILY_FILE)
# Align the point-in-time output column names with the dashboard's chart helpers.
daily_df = daily_df.rename(columns={
    "Net_Return_25bps": "Portfolio_Daily_Return",
    "PR_Return": "NIFTY50_PR_Daily_Return",
    "TRI_Return": "NIFTY50_TRI_Daily_Return",
})
selections_df = selections_df.rename(columns={
    "Company": "Symbol",
    "Formation_Year": "Year",
    "Initial_Weight": "Weight",
    "Lookback_Sharpe_Zero_RF": "Sharpe_Ratio",
    "Lookback_Volatility": "Annualized_Volatility",
})


# ============================================================
# HELPERS
# ============================================================

def find_column(df, candidates):
    if df.empty:
        return None

    lookup = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    for candidate in candidates:
        for name, original in lookup.items():
            if candidate.lower() in name:
                return original

    return None


def numeric_value(row, candidates, default=np.nan):
    if row is None:
        return default

    lookup = {
        str(col).strip().lower(): col
        for col in row.index
    }

    for candidate in candidates:
        col = lookup.get(candidate.lower())

        if col is not None:
            try:
                return float(row[col])
            except (TypeError, ValueError):
                continue

    return default


def as_percent(value):
    if pd.isna(value):
        return 0.0

    return float(value) * 100


def percent_text(value):
    value = as_percent(value)

    if pd.isna(value):
        return "N/A"

    return f"{value:,.2f}%"


def number_text(value, decimals=2):
    if pd.isna(value):
        return "N/A"

    return f"{float(value):,.{decimals}f}"


def make_empty_figure(message):
    fig = go.Figure()

    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=12, color=MUTED),
    )

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )

    return fig


def style_figure(fig, height=250):
    fig.update_layout(
        template="plotly_white",
        height=height,
        autosize=True,
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        font=dict(
            family="Segoe UI, Arial, sans-serif",
            size=10,
            color=NAVY,
        ),
        margin=dict(l=38, r=12, t=12, b=32),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=9, color=NAVY),
        ),
        hoverlabel=dict(
            bgcolor=WHITE,
            bordercolor=GRID,
            font_color=NAVY,
        ),
    )

    fig.update_xaxes(
        showgrid=False,
        linecolor=GRID,
        tickfont=dict(size=9, color=MUTED),
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID,
        zerolinecolor=GRID,
        tickfont=dict(size=9, color=MUTED),
    )

    return fig


def make_metric(label, value, subtitle, color):
    return html.Div(
        className="metric-card",
        style={"--accent": color},
        children=[
            html.Div(label, className="metric-label"),
            html.Div(value, className="metric-value"),
            html.Div(subtitle, className="metric-subtitle"),
        ],
    )


def make_panel(title, content, class_name="report-panel"):
    return html.Section(
        className=class_name,
        children=[
            html.H2(title, className="panel-title"),
            content,
        ],
    )


def make_graph(fig):
    return dcc.Graph(
        figure=fig,
        config={
            "displayModeBar": False,
            "responsive": True,
        },
        className="report-graph",
    )


def make_table(df, max_rows=None):
    if df.empty:
        return html.Div(
            "No data available.",
            className="empty-table",
        )

    if max_rows:
        df = df.head(max_rows)

    return dash_table.DataTable(
        data=df.to_dict("records"),
        columns=[
            {
                "name": str(col).replace("_", " ").upper(),
                "id": col,
            }
            for col in df.columns
        ],
        style_table={
            "width": "100%",
            "overflowX": "auto",
        },
        style_cell={
            "fontFamily": "Segoe UI, Arial, sans-serif",
            "fontSize": "9px",
            "padding": "5px 6px",
            "textAlign": "left",
            "whiteSpace": "normal",
            "height": "auto",
            "minWidth": "45px",
            "maxWidth": "130px",
            "border": "none",
            "color": NAVY,
            "backgroundColor": WHITE,
        },
        style_header={
            "fontWeight": "700",
            "fontSize": "8px",
            "color": MUTED,
            "backgroundColor": "#F2F6FB",
            "borderBottom": f"1px solid {GRID}",
            "textTransform": "uppercase",
        },
        style_data={
            "borderBottom": f"1px solid {GRID}",
        },
    )


# ============================================================
# SUMMARY METRICS
# ============================================================

summary_row = (
    summary_df.iloc[0]
    if not summary_df.empty
    else None
)

total_return = numeric_value(
    summary_row,
    ["Total_Return", "Total Return", "Portfolio_Return"],
)

cagr = numeric_value(
    summary_row,
    ["CAGR", "Annualized_Return", "Annualized Return"],
)

sharpe = numeric_value(
    summary_row,
    [
        "Sharpe_Zero_RF",
        "Sharpe_Ratio",
        "Sharpe Ratio",
        "Sharpe",
    ],
)

max_drawdown = numeric_value(
    summary_row,
    ["Max_Drawdown", "Maximum_Drawdown", "Max Drawdown"],
)

annual_volatility = numeric_value(
    summary_row,
    [
        "Annualized_Volatility",
        "Annualized Volatility",
        "Volatility",
    ],
)


# ============================================================
# DAILY DATA AND REPORT PERIOD
# ============================================================

date_col = find_column(
    daily_df,
    ["Date", "Datetime", "Trading_Date"],
)

portfolio_return_col = find_column(
    daily_df,
    [
        "Portfolio_Daily_Return",
        "Portfolio_Return",
        "Portfolio Return",
    ],
)

price_return_col = find_column(
    daily_df,
    [
        "NIFTY50_PR_Daily_Return",
        "NIFTY50_Price_Daily_Return",
    ],
)

tri_return_col = find_column(
    daily_df,
    [
        "NIFTY50_TRI_Daily_Return",
        "NIFTY50_Total_Return_Daily_Return",
    ],
)

if date_col:
    daily_df[date_col] = pd.to_datetime(
        daily_df[date_col],
        errors="coerce",
    )

    daily_df = (
        daily_df.dropna(subset=[date_col])
        .sort_values(date_col)
        .reset_index(drop=True)
    )

if not daily_df.empty and date_col:
    start_date = daily_df[date_col].min()
    end_date = daily_df[date_col].max()
else:
    start_date = pd.NaT
    end_date = pd.NaT

    if summary_row is not None:
        try:
            start_date = pd.to_datetime(
                summary_row.get("Start_Date")
            )
            end_date = pd.to_datetime(
                summary_row.get("End_Date")
            )
        except Exception:
            pass

if pd.notna(start_date) and pd.notna(end_date):
    report_period = (
        f"{start_date:%d %b %Y} — "
        f"{end_date:%d %b %Y}"
    )
else:
    report_period = "Full historical backtest"


# ============================================================
# PORTFOLIO GROWTH
# ============================================================

growth_fig = make_empty_figure(
    "Daily return data unavailable"
)

if (
    not daily_df.empty
    and date_col
    and portfolio_return_col
):
    plot_df = daily_df.copy()

    for col in [
        portfolio_return_col,
        price_return_col,
        tri_return_col,
    ]:
        if col:
            plot_df[col] = (
                pd.to_numeric(plot_df[col], errors="coerce")
                .fillna(0)
            )

    plot_df["Portfolio_Growth"] = (
        1 + plot_df[portfolio_return_col]
    ).cumprod()

    growth_fig = go.Figure()

    growth_fig.add_trace(
        go.Scatter(
            x=plot_df[date_col],
            y=plot_df["Portfolio_Growth"],
            name="Portfolio",
            mode="lines",
            line=dict(color=TEAL, width=2.5),
            fill="tozeroy",
            fillcolor="rgba(22,191,164,0.10)",
        )
    )

    if price_return_col:
        plot_df["Price_Growth"] = (
            1 + plot_df[price_return_col]
        ).cumprod()

        growth_fig.add_trace(
            go.Scatter(
                x=plot_df[date_col],
                y=plot_df["Price_Growth"],
                name="NIFTY 50 Price",
                mode="lines",
                line=dict(color=BLUE, width=1.7),
            )
        )

    if tri_return_col:
        plot_df["TRI_Growth"] = (
            1 + plot_df[tri_return_col]
        ).cumprod()

        growth_fig.add_trace(
            go.Scatter(
                x=plot_df[date_col],
                y=plot_df["TRI_Growth"],
                name="NIFTY 50 TRI",
                mode="lines",
                line=dict(color=ORANGE, width=1.7),
            )
        )

    growth_fig.update_layout(
        yaxis_title="Growth of ₹1",
        xaxis_title="",
        hovermode="x unified",
    )

    growth_fig = style_figure(growth_fig, height=245)


# ============================================================
# ANNUAL RETURNS
# ============================================================

annual_fig = make_empty_figure(
    "Annual performance data unavailable"
)

if not annual_df.empty:
    year_col = find_column(
        annual_df,
        ["Year", "Calendar_Year"],
    )

    annual_return_col = find_column(
        annual_df,
        ["Total_Return", "Annual_Return", "Return"],
    )

    if year_col and annual_return_col:
        chart_df = annual_df[
            [year_col, annual_return_col]
        ].copy()

        chart_df[year_col] = chart_df[year_col].astype(str)

        chart_df[annual_return_col] = (
            pd.to_numeric(
                chart_df[annual_return_col],
                errors="coerce",
            )
        )

        chart_df[annual_return_col] = (
            chart_df[annual_return_col].apply(as_percent)
        )

        chart_df = chart_df.dropna(
            subset=[annual_return_col]
        )

        colors = [
            TEAL if value >= 0 else RED
            for value in chart_df[annual_return_col]
        ]

        annual_fig = go.Figure(
            go.Bar(
                x=chart_df[year_col],
                y=chart_df[annual_return_col],
                marker_color=colors,
                marker_line_width=0,
                hovertemplate=(
                    "%{x}<br>"
                    "Return: %{y:.2f}%"
                    "<extra></extra>"
                ),
            )
        )

        annual_fig.update_layout(
            yaxis_title="Return (%)",
            xaxis_title="",
            showlegend=False,
        )

        annual_fig = style_figure(
            annual_fig,
            height=245,
        )


# ============================================================
# DRAWDOWN
# ============================================================

drawdown_fig = make_empty_figure(
    "Drawdown data unavailable"
)

if (
    not daily_df.empty
    and date_col
    and portfolio_return_col
):
    dd_df = daily_df[
        [date_col, portfolio_return_col]
    ].copy()

    dd_df[portfolio_return_col] = (
        pd.to_numeric(
            dd_df[portfolio_return_col],
            errors="coerce",
        ).fillna(0)
    )

    dd_df["Growth"] = (
        1 + dd_df[portfolio_return_col]
    ).cumprod()

    dd_df["Peak"] = dd_df["Growth"].cummax()

    dd_df["Drawdown"] = (
        dd_df["Growth"] / dd_df["Peak"] - 1
    ) * 100

    drawdown_fig = go.Figure(
        go.Scatter(
            x=dd_df[date_col],
            y=dd_df["Drawdown"],
            name="Drawdown",
            mode="lines",
            line=dict(color=RED, width=1.6),
            fill="tozeroy",
            fillcolor="rgba(240,100,100,0.10)",
        )
    )

    drawdown_fig.update_layout(
        yaxis_title="Drawdown (%)",
        xaxis_title="",
        showlegend=False,
    )

    drawdown_fig = style_figure(
        drawdown_fig,
        height=190,
    )


# ============================================================
# LATEST PORTFOLIO SELECTION
# ============================================================

latest_holdings = selections_df.copy()

selection_year_col = find_column(
    latest_holdings,
    [
        "Year",
        "Selection_Year",
        "Portfolio_Year",
        "Holding_Period",
    ],
)

latest_year_label = "Latest"

if (
    not latest_holdings.empty
    and selection_year_col
):
    latest_holdings[selection_year_col] = (
        pd.to_numeric(
            latest_holdings[selection_year_col],
            errors="coerce",
        )
    )

    latest_year = latest_holdings[
        selection_year_col
    ].max()

    if pd.notna(latest_year):
        latest_holdings = latest_holdings[
            latest_holdings[selection_year_col]
            == latest_year
        ].copy()

        latest_year_label = str(int(latest_year))


# ============================================================
# PORTFOLIO ALLOCATION DONUT
# ============================================================

allocation_fig = make_empty_figure(
    "Portfolio holdings unavailable"
)

symbol_col = find_column(
    latest_holdings,
    ["Symbol", "Ticker", "Stock", "Stock_Symbol"],
)

weight_col = find_column(
    latest_holdings,
    [
        "Weight",
        "Portfolio_Weight",
        "Allocation",
        "Weight_Percentage",
    ],
)

if not latest_holdings.empty and symbol_col:
    allocation_df = latest_holdings.copy()

    allocation_df[symbol_col] = (
        allocation_df[symbol_col].astype(str)
    )

    allocation_df = allocation_df.dropna(
        subset=[symbol_col]
    )

    # Aggregate repeated symbols to avoid duplicate slices.
    if weight_col:
        allocation_df[weight_col] = (
            pd.to_numeric(
                allocation_df[weight_col],
                errors="coerce",
            )
        )

        allocation_df = allocation_df.dropna(
            subset=[weight_col]
        )

        allocation_df = allocation_df[
            allocation_df[weight_col] > 0
        ]

        allocation_df = (
            allocation_df.groupby(
                symbol_col,
                as_index=False,
            )[weight_col]
            .sum()
            .sort_values(
                weight_col,
                ascending=False,
            )
        )

        if not allocation_df.empty:
            allocation_fig = go.Figure(
                go.Pie(
                    labels=allocation_df[symbol_col],
                    values=allocation_df[weight_col],
                    hole=0.60,
                    sort=False,
                    textinfo="none",
                    marker=dict(
                        colors=[
                            BLUE,
                            TEAL,
                            PURPLE,
                            ORANGE,
                            "#54A0FF",
                            "#FF6B6B",
                            "#5C7CFA",
                            "#20C997",
                            "#FCC419",
                            "#9775FA",
                        ],
                        line=dict(
                            color=WHITE,
                            width=2,
                        ),
                    ),
                    hovertemplate=(
                        "%{label}<br>"
                        "Weight: %{percent}"
                        "<extra></extra>"
                    ),
                )
            )

            allocation_fig.add_annotation(
                text=f"{len(allocation_df)}<br>stocks",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(
                    size=13,
                    color=NAVY,
                ),
            )

    else:
        # If weights are not in the source, do not invent them.
        # Display an equal-weight illustration instead.
        symbols = (
            allocation_df[symbol_col]
            .drop_duplicates()
            .tolist()
        )

        if symbols:
            allocation_fig = go.Figure(
                go.Pie(
                    labels=symbols,
                    values=[1] * len(symbols),
                    hole=0.60,
                    sort=False,
                    textinfo="none",
                    marker=dict(
                        colors=[
                            BLUE,
                            TEAL,
                            PURPLE,
                            ORANGE,
                            "#54A0FF",
                            "#FF6B6B",
                            "#5C7CFA",
                            "#20C997",
                            "#FCC419",
                            "#9775FA",
                        ],
                        line=dict(
                            color=WHITE,
                            width=2,
                        ),
                    ),
                    hovertemplate=(
                        "%{label}<br>"
                        "Equal-weight illustration"
                        "<extra></extra>"
                    ),
                )
            )

            allocation_fig.add_annotation(
                text="Equal<br>weight",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(
                    size=11,
                    color=NAVY,
                ),
            )

allocation_fig.update_layout(
    showlegend=True,
    legend=dict(
        orientation="v",
        yanchor="middle",
        y=0.5,
        xanchor="left",
        x=1.02,
        font=dict(size=8, color=NAVY),
    ),
    margin=dict(l=0, r=75, t=0, b=0),
    paper_bgcolor=WHITE,
)

allocation_fig = style_figure(
    allocation_fig,
    height=190,
)


# ============================================================
# BENCHMARK COMPARISON TABLE
# ============================================================


benchmark_display = pd.DataFrame()

if not benchmark_df.empty:
    benchmark_display = benchmark_df.copy()

    # Keep the benchmark identity column and required metrics.
    display_columns = [
        "Benchmark",
        "Observations",
        "Start_Date",
        "End_Date",
        "Total_Return",
        "CAGR",
        "Annualized_Volatility",
    ]

    available_columns = [
        col for col in display_columns
        if col in benchmark_display.columns
    ]

    benchmark_display = benchmark_display[available_columns].copy()

    # Use readable benchmark names.
    benchmark_labels = {
        "Portfolio_Net_25bps": "Portfolio Net (25 bps)",
        "NIFTY50_PR": "NIFTY 50 Price Return",
        "NIFTY50_TRI": "NIFTY 50 Total Return",
    }

    benchmark_display["Benchmark"] = (
        benchmark_display["Benchmark"].map(benchmark_labels)
    )

    # Format percentage metrics.
    percentage_columns = [
        "Total_Return",
        "CAGR",
        "Annualized_Volatility",
    ]

    for col in percentage_columns:
        if col in benchmark_display.columns:
            benchmark_display[col] = (
                pd.to_numeric(
                    benchmark_display[col],
                    errors="coerce",
                )
                .apply(as_percent)
                .map(
                    lambda value: (
                        f"{value:.2f}%"
                        if pd.notna(value)
                        else "N/A"
                    )
                )
            )

    # Format observation count.
    if "Observations" in benchmark_display.columns:
        benchmark_display["Observations"] = (
            pd.to_numeric(
                benchmark_display["Observations"],
                errors="coerce",
            )
            .map(
                lambda value: (
                    f"{value:,.0f}"
                    if pd.notna(value)
                    else "N/A"
                )
            )
        )

    # Display-friendly column headings.
    benchmark_display = benchmark_display.rename(
        columns={
            "Benchmark": "Strategy",
            "Observations": "Observations",
            "Start_Date": "Start Date",
            "End_Date": "End Date",
            "Total_Return": "Total Return",
            "CAGR": "CAGR",
            "Annualized_Volatility": "Annualised Volatility",
        }
    )


# ============================================================
# HOLDINGS TABLE - LATEST YEAR, UNIQUE SYMBOLS
# ============================================================

stocks_display = pd.DataFrame()

if not latest_holdings.empty:
    symbol_col = find_column(
        latest_holdings,
        ["Symbol", "Ticker", "Stock", "Stock_Symbol"],
    )

    preferred_columns = [
        symbol_col,
        find_column(
            latest_holdings,
            ["Industry", "Sector"],
        ),
        find_column(
            latest_holdings,
            ["CAGR", "Annualized_Return"],
        ),
        find_column(
            latest_holdings,
            ["Annualized_Volatility", "Volatility"],
        ),
        find_column(
            latest_holdings,
            ["Sharpe_Ratio", "Sharpe"],
        ),
        find_column(
            latest_holdings,
            ["Max_Drawdown", "Maximum_Drawdown"],
        ),
        find_column(
            latest_holdings,
            ["Weight", "Portfolio_Weight"],
        ),
    ]

    columns = []

    for col in preferred_columns:
        if (
            col
            and col in latest_holdings.columns
            and col not in columns
        ):
            columns.append(col)

    if not columns:
        columns = list(
            latest_holdings.columns[:6]
        )

    stocks_display = latest_holdings[
        columns
    ].copy()

    if symbol_col and symbol_col in stocks_display.columns:
        stocks_display = (
            stocks_display.drop_duplicates(
                subset=[symbol_col],
                keep="first",
            )
        )

    stocks_display = stocks_display.head(10)

    for col in stocks_display.columns:
        if pd.api.types.is_numeric_dtype(
            stocks_display[col]
        ):
            lower = str(col).lower()

            if any(
                word in lower
                for word in [
                    "cagr",
                    "volatility",
                    "drawdown",
                    "weight",
                ]
            ):
                stocks_display[col] = (
                    stocks_display[col]
                    .apply(as_percent)
                    .map(
                        lambda value: (
                            f"{value:.2f}%"
                            if pd.notna(value)
                            else "—"
                        )
                    )
                )
            else:
                stocks_display[col] = (
                    stocks_display[col]
                    .map(
                        lambda value: (
                            f"{value:.2f}"
                            if pd.notna(value)
                            else "—"
                        )
                    )
                )


# ============================================================
# DASH APP
# ============================================================

app = Dash(
    __name__,
    title="NiftyVisionAI Portfolio Strategy Report",
)

app.layout = html.Div(
    className="report-page",
    children=[
        html.Div(
            className="screen-toolbar",
            children=[
                html.Div(
                    children=[
                        html.Div(
                            "NiftyVisionAI",
                            className="toolbar-brand",
                        ),
                        html.Div(
                            "Portfolio Strategy Report",
                            className="toolbar-subtitle",
                        ),
                    ]
                ),
                html.Button(
                    "Print / Save PDF",
                    id="print-btn",
                    n_clicks=0,
                    className="print-button",
                ),
            ],
        ),

        html.Header(
            className="report-header",
            children=[
                html.Div(
                    children=[
                        html.Div(
                            "NIFTYVISIONAI",
                            className="brand-kicker",
                        ),
                        html.H1(
                            "Portfolio Strategy Report"
                        ),
                        html.P(
                            "Historical backtest • NIFTY 50 strategy",
                            className="report-description",
                        ),
                    ]
                ),
                html.Div(
                    className="period-box",
                    children=[
                        html.Div(
                            "BACKTEST PERIOD",
                            className="period-label",
                        ),
                        html.Div(
                            report_period,
                            className="period-value",
                        ),
                    ],
                ),
            ],
        ),

        html.Div(
            className="metrics-grid",
            children=[
                make_metric(
                    "TOTAL RETURN",
                    percent_text(total_return),
                    "Cumulative backtest return",
                    TEAL,
                ),
                make_metric(
                    "CAGR",
                    percent_text(cagr),
                    "Annualized growth",
                    BLUE,
                ),
                make_metric(
                    "SHARPE RATIO",
                    number_text(sharpe),
                    "Risk-adjusted return",
                    PURPLE,
                ),
                make_metric(
                    "MAX DRAWDOWN",
                    percent_text(max_drawdown),
                    "Largest peak-to-trough decline",
                    RED,
                ),
                make_metric(
                    "ANNUAL VOLATILITY",
                    percent_text(annual_volatility),
                    "Annualized portfolio risk",
                    ORANGE,
                ),
            ],
        ),

        html.Div(
            className="charts-grid",
            children=[
                make_panel(
                    "Portfolio Growth vs NIFTY 50",
                    make_graph(growth_fig),
                    "growth-panel",
                ),
                make_panel(
                    "Annual Returns",
                    make_graph(annual_fig),
                    "annual-panel",
                ),
            ],
        ),

        html.Div(
            className="lower-grid",
            children=[
                make_panel(
                    "Risk Profile",
                    make_graph(drawdown_fig),
                    "risk-panel",
                ),
                make_panel(
                    f"Portfolio Allocation ({latest_year_label})",
                    make_graph(allocation_fig),
                    "allocation-panel",
                ),
                make_panel(
                    "Benchmark Comparison",
                    make_table(benchmark_display),
                    "benchmark-panel",
                ),
            ],
        ),

        make_panel(
            f"Portfolio Holdings — {latest_year_label}",
            make_table(stocks_display),
            "stocks-panel",
        ),

        html.Footer(
            className="report-footer",
            children=(
                "NiftyVisionAI • Research and educational backtest • "
                "Historical data only • Not investment advice"
            ),
        ),

        html.Div(
            id="print-status",
            className="hidden-status",
        ),
    ],
)


# ============================================================
# PRINT BUTTON
# ============================================================

clientside_callback(
    """
    function(n_clicks) {
        if (n_clicks && n_clicks > 0) {
            window.print();
        }
        return "";
    }
    """,
    Output("print-status", "children"),
    Input("print-btn", "n_clicks"),
    prevent_initial_call=True,
)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    print("\nStarting NiftyVisionAI Portfolio Report...")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Processed data: {DATA_DIR}")
    print("Open: http://127.0.0.1:8051/\n")

    app.run(
        host="127.0.0.1",
        port=8051,
        debug=False,
    )