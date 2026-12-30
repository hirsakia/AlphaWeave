# Earlier versions

| | Idea | Result |
|---|---|---|
| V2.9 | A graph neural network (GraphSAGE) learns which stocks move together, from their returns and the descriptions of the companies, and recommends stocks related to one that you name | Finds links that were hidden from it with an AUC of 0.94 (starting from BlackRock), 0.84 (Visa), 0.97 (Goldman Sachs) and 0.95 (JPMorgan) |
| V3.2 to V3.9 | The recommendations become a portfolio, tested month by month | 24 backtests of V3.6 and V3.7, starting from Goldman Sachs, Johnson & Johnson and Coca-Cola, end with Sharpe ratios between -0.8 and 1.9. In V3.9, the same settings run twice gave 0.10 and 1.19 after the market's part was taken out |
| V4 | Rewritten: directed links, corrected for the number of tests, positions from an optimizer, and the market's part reported separately | Sharpe ratio 0.83 over 14 months, but 0.10 without the market's part. Neither differs from zero in so short a time |
| V5 | Links from companies that name each other in SEC filings, instead of prices | Written, no saved result |
| V6 | The largest US stocks, features checked for any look at the future, and customers from the numbers that companies tag in their reports | The groundwork stands, but the table of customers stayed empty |

V5 and V6 pointed the way: the links stand in the reports. V7 reads their sentences.

## What is here

| | |
|---|---|
| `V2.9.1/` | The package and a notebook that runs it |
| `AlphaWeave_V4.ipynb` | The last version that started from prices, with its backtest |

Both need a free key from polygon.io in the environment variable `POLYGON_API_KEY`:

    pip install yfinance pandas numpy networkx matplotlib scipy torch torch_geometric sentence_transformers

A note on V2.9: the graph and the links in its test come from the same 18 months, so the AUC says how well the network fills gaps in the graph, not how well it sees the future. V4 was built to test that.
