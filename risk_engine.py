import numpy as np
import pandas as pd
from scipy import stats
import plotly.graph_objects as go
from dash import Dash, html, dcc
import yfinance as yf

tickers = ["AAPL", "MSFT", "JPM", "JNJ", "XOM"]
weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2])

print("Downloading market data...")
data = yf.download(tickers, period="5y", interval="1d",
                   auto_adjust=True, progress=False)
prices = data["Close"][tickers].dropna()

log_returns = np.log(prices / prices.shift(1)).dropna()
portfolio_returns = log_returns.dot(weights)

print("\n" + "=" * 60)
print("PORTFOLIO DATA SUMMARY")
print("=" * 60)
print(f"Date range: {portfolio_returns.index[0]:%Y-%m-%d} to {portfolio_returns.index[-1]:%Y-%m-%d}")
print(f"Trading days: {len(portfolio_returns)}")
print(f"Mean daily return: {portfolio_returns.mean():.6f}")
print(f"Daily std deviation: {portfolio_returns.std():.6f}")
print(f"Annualised return: {portfolio_returns.mean() * 252:.4f}")
print(f"Annualised volatility: {portfolio_returns.std() * np.sqrt(252):.4f}")

print("\n" + "=" * 60)
print("METHOD 1: HISTORICAL SIMULATION")
print("=" * 60)

hist_var_95 = np.percentile(portfolio_returns, 5)
hist_var_99 = np.percentile(portfolio_returns, 1)
hist_cvar_95 = portfolio_returns[portfolio_returns <= hist_var_95].mean()
hist_cvar_99 = portfolio_returns[portfolio_returns <= hist_var_99].mean()

print(f"95% VaR: {hist_var_95*100:.4f}%")
print(f"99% VaR: {hist_var_99*100:.4f}%")
print(f"95% CVaR: {hist_cvar_95*100:.4f}%")
print(f"99% CVaR: {hist_cvar_99*100:.4f}%")


print("\n" + "=" * 60)
print("METHOD 2: VARIANCE-COVARIANCE (PARAMETRIC)")
print("=" * 60)

mu = portfolio_returns.mean()
sigma = portfolio_returns.std()

for level, alpha in [(95, 0.05), (99, 0.01)]:
    z = stats.norm.ppf(alpha)
    var = mu + z * sigma
    cvar = mu - sigma * stats.norm.pdf(z) / alpha
    print(f"{level}% VaR: {var*100:.4f}%")
    print(f"{level}% CVaR: {cvar*100:.4f}%")

    mu = portfolio_returns.mean()
sigma = portfolio_returns.std()

np.random.seed(42)
sims = np.random.normal(mu, sigma, 10000)
mc_var_95, mc_var_99 = np.percentile(sims, [5, 1])
mc_cvar_95 = sims[sims <= mc_var_95].mean()
mc_cvar_99 = sims[sims <= mc_var_99].mean()

z95, z99 = stats.norm.ppf([0.05, 0.01])
vc_var_95, vc_var_99 = mu + z95 * sigma, mu + z99 * sigma
vc_cvar_95 = mu - sigma * stats.norm.pdf(z95) / 0.05
vc_cvar_99 = mu - sigma * stats.norm.pdf(z99) / 0.01

methods = ["Historical", "Variance-Covariance", "Monte Carlo"]
results = {
    "VaR 95%": [hist_var_95, vc_var_95, mc_var_95],
    "CVaR 95%": [hist_cvar_95, vc_cvar_95, mc_cvar_95],
    "VaR 99%": [hist_var_99, vc_var_99, mc_var_99],
    "CVaR 99%": [hist_cvar_99, vc_cvar_99, mc_cvar_99],
}
table = pd.DataFrame(results, index=methods) * 100
print("\nALL METHODS (%)")
print(table.round(4))

fig_distribution = go.Figure(go.Histogram(
    x=portfolio_returns, nbinsx=100,
    histnorm="probability density", name="Daily returns"))
for value, colour, name in zip(results["VaR 95%"],
                               ["red", "orange", "green"], methods):
    fig_distribution.add_trace(go.Scatter(
        x=[value, value], y=[0, 50], mode="lines",
        line=dict(color=colour, dash="dash"), name=f"{name} VaR 95%"))
fig_distribution.update_layout(title="Return distribution and 95% VaR")

fig_bars = go.Figure()
for metric in results:
    fig_bars.add_trace(go.Bar(name=metric, x=methods, y=table[metric].abs()))
fig_bars.update_layout(title="Loss estimates by method (%)", barmode="group")


app = Dash(__name__)
app.layout = html.Div(style={"fontFamily": "Arial", "padding": "20px"}, children=[
    html.H1("Portfolio Risk Analytics Engine"),
    html.P("Equal weights: AAPL, MSFT, JPM, JNJ, XOM | 5 years of daily data"),
    dcc.Graph(figure=fig_distribution),
    dcc.Graph(figure=fig_bars),
])

if __name__ == "__main__":
    app.run(debug=False)