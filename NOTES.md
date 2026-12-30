# AlphaWeave: notes

All commands run in the folder `alphaweave`.

Who supplies whom is buried in annual reports. AlphaWeave reads it out with a local language model, forecasts how fast each supplier will grow, picks suppliers, decides how much of each to hold, and writes its list down before the outcome is known.

| Step | What it does | How it is tested |
|---|---|---|
| 1 Read | A local language model (Qwen3-8B) reads annual reports and maps who supplies whom | big customers that companies tag by name, and random links graded by a stronger model |
| 2 Predict | Next quarter's sales growth of each supplier, from what its customers sell and spend: a linear model, and a graph neural network that has to beat it | average miss (MAE) with and without the customers, and with random companies in their place |
| 3 Pick | The fifth of the suppliers whose forecast rises most because of their customers | return against all suppliers |
| 4 Size | The sizes with the smallest average loss on the worst 5% of days (conditional value at risk) | average loss on the worst 5% of days against equal parts |
| 5 Record | Every month's list and all forecasts are saved with their date | nobody can tune them afterwards |

    export SEC_CONTACT=you@example.com        # the SEC asks every program for a contact address
    bash night.sh                             # step 1: checks every link with looked-up evidence (GPU, many hours)
    bash month.sh                             # once a month: reads new annual reports, checks their links, then does steps 2 to 5
    bash pipeline.sh                          # steps 2 to 5 (about 15 minutes, once a month; a GPU helps but is not needed)
    bash pipeline.sh assess                   # what holds and what does not: every claim checked once more (a few minutes)
    bash pipeline.sh retrain                  # what is retraining worth: once, every year or every month
    bash student.sh                           # trains a small model that learns to read from the LLM, and tests it (GPU, some hours)
    bash everyone.sh                          # the small model reads every US company, also those that are gone, and the forecasts are tested again (some hours)
    bash alpha.sh                             # do the changes from one annual report to the next earn money? (waits for everyone.sh, no GPU)
    bash risk.sh                              # does the map know who is in danger? (waits for alpha.sh, no GPU)
    bash start.sh                             # starts these four, or shows how far they are
    bash pipeline.sh proof                    # does the AI matter (tags, keywords, first and second map), and does the market already know (the stock on report days)?
    bash pipeline.sh century                  # the tail-risk sizes on 49 US industries since 1926 (a few minutes)

It writes `pipeline.md` (the results, with a short table first), `pipeline.png`, and the dated lists `record_v3.json` (linear model) and `record_gnn.json` (network).

It can also look at one stock:

    python alphaweave.py find NVDA            # suppliers, hidden suppliers behind them, what changed since last year, and a page with the proof
    python alphaweave.py follow NVDA          # only what is unusual in its web right now
    python alphaweave.py theme "liquid cooling" "data center"

## Step 1, Read

1. It takes annual reports from the SEC (10-K and 20-F) and picks the sentences that talk about supply and name another company.
2. The model says who supplies whom, and with what. Every company and product must be written in the sentence, or the link is thrown out. Each link keeps its sentence and the address of the filing.
3. Every link is checked with evidence (`verify`): it searches the report and the other company's own report, by keywords (BM25) and by meaning (bge-base), reorders the best with a cross-encoder (bge-reranker), and asks what the two companies really are to each other. It asks twice, with the options in both orders, because models lean towards the first one, and it thinks before it answers when it is not nearly certain.

Results:

- 5,740 reports of 1,518 companies, 2018 to 2026. The current map has 6,433 links, 2,183 of them between two listed companies.
- **Found:** of 937 customers that companies tag by name in their reports, it finds 704 (75%). Before the second check it was 51%. The check does not see the tags.
- **Right:** of 220 random links between listed companies, a stronger model judged 186 right (85%, 95% range 79% to 89%; three samples: 88% of 120, 90% of 40, 75% of 60). The errors are mostly loans, one-off deals and links that point the wrong way.
- **Against a keyword search on the same 1,457 reports** (every listed company named in a sentence about supply; 160 links graded blind by a stronger model): the keyword search finds 5,628 links, 23% of them right (plus or minus 8 points), and 55% of the 210 customers tagged in these reports. The LLM with its second check finds 2,098 links, 90% of them right in this sample, and 62% of the tagged customers. The keyword search takes "align the interests" for Align Technology and "input VAT" for VAT Group.

**A small model that reads like the large one** (`student.py`). The LLM needs about 35 GPU hours for 5,118 reports, so it can never read everything. Its checked answers teach ModernBERT-base (150 million weights) one question: a sentence names a listed company; is it a customer of the company that wrote the report, its supplier, or neither? Five networks for each of three seeds, each one without a fifth of the companies, and every report is read only by networks that never saw its company. It has to beat a keyword search and a logistic regression on word counts, on the same reports, with links graded blind.

Results on the 4,869 reports that the LLM read in full:

| | Links between listed companies | Finds of the tagged customers | Right (60 links each, graded blind by a stronger model) |
|---|---|---|---|
| Keyword search | 10,428 | 80% | 30% (20% to 43%) |
| Word counts, logistic regression | 3,432 | 81% | 72% (59% to 81%) |
| **Small model** | 2,986 | 79% | **75%** (63% to 84%) |
| LLM, first version | 2,076 | 61% | 87% (76% to 93%) |
| LLM with its second check | 2,820 | 79% | 75% (63% to 84%) |

- It is right far more often than the keyword search (+45 points, 29 to 61), which was a main test. It does not find more of the tagged customers (-1 point, -5 to 5), and its map does not give a stronger signal (+0.2 points, -0.7 to 1.2). Both were main tests too.
- No difference from the LLM with its check could be measured (0 points, -15 to 15), and it takes about 900 times less GPU time per report (0.027 seconds for three networks against 25, training not counted). The LLM also finds companies that are not listed, and what is sold.
- With 60 links each, word counts cannot be told apart from it (+3 points, -12 to 19).

**Everybody** (`everyone.py`). The small model then reads every company that told the SEC sales of at least $20 million in a year since 2017, also those that were bought, went private or broke. Banks, insurers and property companies are left out. The main question, fixed before any result: do suppliers that the first map did not have follow their customers as well?

Result: yes. 27,472 reports of 4,250 companies, 11 GPU minutes. Among 1,202 suppliers that the first map did not have, the outer fifths end up 4.6 points of sales growth apart (2.8 to 6.6; 14,852 forecasts), 2.9 (1.0 to 4.9) more than with random companies of the customers' industries. 4.2 (0.9 to 7.8) for the 530 suppliers that have stopped reporting, 3.4 (1.6 to 5.5) without the ten that carry it most. Graded blind, 73 of 100 links are right (64 to 81) and 15 of 100 of the keyword search's (9 to 23). One main test failed: it finds 67% of the customers that companies tag by name, the keyword search 71% (with 14,271 links instead of 5,656).

**Riding the wave sooner** (`hidden.py`). When a company sells more, the companies that sell to it sell more too, a little later. So their stocks should follow with a lag. Caterpillar shows when that is true:

| | Growth of its power generation sales | Its stock | S&P 500 |
|---|---|---|---|
| 2023 | +29% | +26% | +26% |
| 2024 | +22% | +25% | +25% |
| 2025 | +33% | +60% | +18% |
| 2026 to Dec 24 | +33% (nine months) | +4% (up 80% by the end of June, then down 44%) | +10% |

For two years the sales grew and the stock showed nothing. When everybody knew the link, the lag was gone: on December 10, 2026, the day after one data center was paused, the stock fell 7.8%. So the money is in links that are still hidden. Caterpillar's report names no data center company, so the link is looked for by content: which words do the winners of the last year use more often than others, who explains its own growing sales with these words, and does its stock move with those winners yet? One case proves nothing, because it was picked after the fact, so this is one of the two main tests in `alpha.py`, over all companies since 2018. (Sources: Caterpillar's reports to the SEC, totalrealreturns.com.)

**Does it earn money?** (`alpha.py`). A signal earns money only when it knows something that the price does not know yet. What customers sell is news that everybody watches, and the suppliers' stocks do not follow it (see `proof` below). What a company changed in its annual report is just as public, but few people compare two reports of a hundred pages. Three signals, each from two reports in a row: customers gained and lost, how much more the sales depend on a few large customers, and how little the paragraphs about customers and suppliers changed. At every month end all companies are ranked within their industry, the best fifth is bought, the worst fifth is sold short, and every dollar traded costs 0.2%. The two main tests, fixed before any result: do the three together, and does the wave in stocks that do not move with it yet, earn anything after costs, beyond the six known factors? Two known ideas run beside them as yardsticks: the wording of the whole report (Cohen, Malloy and Nguyen 2020) and the customers' stocks (Cohen and Frazzini 2008).

Result: no. The wave earned -0.6% a year after costs and beyond the six known factors (97.5% range -7.2 to 4.4), the three changes together +2.3% (-2.5 to 7.1), in 105 months. With an effect of that size it would take decades to tell it from luck.

**Who is in danger?** (`risk.py`). A return disappears once others know about it. Danger does not: a bank that knows whose sales are about to collapse is better off, even when everybody else knows it as well. Two main tests, fixed before any result: 1. Do suppliers whose customers do badly see their own sales collapse (to three quarters of the year before, or lower) more often than their own numbers suggest? They are sorted by their real customers against random companies of the same industries, so neither the industry nor the number of customers can pass for knowledge. This test has the companies that are gone. 2. On the day a customer's stock crashes, do its suppliers fall more than the past year's prices tell, beyond their industry? On invented data neither test raised a false alarm (50 and 60 worlds without an effect, 97.5% ranges). It also writes `map_all.json.gz`, the newest links of all companies with their sentences.

Result: the map does not know. 1. Collapses: +0.7 points between the outer fifths (97.5% range -0.6 to 2.3; 839 collapses in 21,578 forecasts). 2. On 15,840 supplier-days with a crashing customer, suppliers fell 1.08% and their industries 0.46%, but the past year's prices already explain 0.91% of it, so nothing is left that only the map knows (-0.29%, -0.43 to -0.16).

What did not work: looking up evidence alone added little (of 22 links on which the first version disagreed with the first reader, a person sided with it 9 times). Letting the model think first is what helped.

## Steps 2 to 5

All rules were fixed before any result was seen.

First results (6,056 forecasts for 375 suppliers, 93 months):

| Step | Its test | Without it | With it | Change (95% range) | Proven? |
|---|---|---|---|---|---|
| Predict, linear model | average miss, points of growth | 11.15 | 11.13 | -0.02 (-0.08 to +0.04) | no |
| Predict, graph neural network | the same, against the linear model | 11.13 | 11.12 | less than 0.01 | no, a tie |
| Pick | return a year, after costs | 16.6% | 19.1% | +2.8% (-3.2% to +9.3%) | no |
| Size | average loss on the worst 5% of days | 3.50% | 2.61% | -0.89% (-1.08% to -0.72%) | **yes** |

The change in return is the average monthly difference times 12, so it is not exactly the gap between the two compounded returns.

- The customers do tell something: the fifth of the suppliers whose customers push the forecast up most grew 2.7 points more than the plain forecast said (1.5 to 4.0), and the fifth pushed down most 1.3 points less (0.2 to 2.4). The average miss hardly moves, because a typical quarter is off by 11 points for other reasons.
- `assess` then checked every claim once more. What holds:
  - The outer fifths end up 3.8 points apart (2.0 to 5.6), and 1.2 points when random companies of the customers' industries do the sorting. The difference is 2.6 points (0.7 to 4.5). First half 4.0 points, second half 3.6.
  - The tail-risk sizes have smaller bad days than equal parts, with all nine settings that were tried. They are also smaller than with sizes of one over the volatility (-0.45%, -0.63% to -0.25%).
  - Drawing suppliers anew as well, the outer fifths end up 4.0 points apart (2.2 to 5.8), 2.8 more than with random companies (0.9 to 4.7). Without the ten suppliers that carry it most: 2.4 (0.7 to 4.1).
  - Retraining matters: a model that learned once, in February 2019, misses by 11.96 points instead of 11.13, and the customers' signal is gone (1.3 points, -0.4 to 3.1). Once a year: 11.24.
  - The tail-risk sizes on 49 US industries, 1928 to 2026: Sharpe ratio 0.55 against 0.48 for equal parts (+0.07, 0.00 to 0.14). Almost all of the gain comes from 1950 to 1974; since 2000 it is 0.01. The bad days are smaller in the whole period (2.11% against 2.60%).
- `proof` asked whether the AI matters for the signal, and whether the market knows (18,334 forecasts for 840 suppliers; 6,110 report days):
  - Every map shows the signal, also a plain keyword search: outer fifths 2.7 points apart (1.7 to 3.7), against 2.9 for our map (1.9 to 4.0). The better map did not make it stronger. But the keyword search had read 10,760 reports, and the LLM 5,118.
  - On the day a supplier reports, its stock does not move in the direction that its customers pointed at (0.00%, -0.85% to +0.87%). The test works: between the best and the worst sales surprises, stocks move 4.6% apart (3.6% to 5.6%).
- What does not hold: the extra return of the picks (without the five best stocks +0.1% a year), a better return than equal parts with a quarter in cash (+1.5% a year, -4.6% to +7.5%), and a better Sharpe ratio (+0.13, -0.22 to +0.46).
- The whole chain made 17.4% a year with a Sharpe ratio of 0.82. All suppliers in equal parts: 16.6% and 0.69. S&P 500: 15.0% and 0.68. All suppliers beat a fund with the whole S&P 500 in equal parts by 4.6% a year without any choice, so up to that much comes from the missing companies.

- **Numbers.** Sales, costs and investments come from the SEC's free database, as first reported. Growth is this quarter against the same quarter a year earlier, with both amounts from the same filing, so a merger does not look like growth. Links to lenders, licence partners and buyers of a business are left out, and only customers that the supplier names in its own report count.
- **Forecast.** At every month end, a straight-line model that resists wild quarters (Huber's loss) learns from all outcomes filed by that day, then forecasts the next quarter of each supplier. The plain forecast knows the supplier's own past, its industry and the economy. The main one also knows the customers.
- **Graph neural network** (`gnn.py`). The linear model sees the average of a supplier's customers. The network walks two steps along the links, so it can also use what the customers' other suppliers have already reported, the customers' customers, and effects that are not straight lines. It starts from the linear forecast and learns only what that one misses. Five networks each leave out another fifth of the past; what does not hold up there is shrunk away. Five seeds, each judged alone, on the same quarters. Its settings were chosen on invented data and fixed before the first real result was opened.
- **Retraining.** Every model learns anew at every month end: the sales forecasts from all quarters reported by that day, the sizes from the last two years of prices. A company's links come from its newest annual report and expire after 400 days. The LLM is used as published and is not trained. The backtest does the same, so in every month it knows only what was public by then.
- **Portfolio.** Bought one day later, held for a month, 0.1% for every trade, at most 5% in one company. The sizes come from a linear program over the past two years of daily returns.
- **How sure.** 95% ranges come from drawing quarters, suppliers or blocks of days anew. "Could be luck" means that zero is inside the range.

Two earlier tests, on returns alone:

- `invest` buys the suppliers whose customers rose last month (Cohen and Frazzini, 2008). Since 2018 it made 16.8% a year, and all suppliers together 13.3%. The difference of 3.4 points could be luck (95% range -2.0 to 8.8).
- `test` asks whether a supplier's stock follows its customers' stocks. After a month it does by 0.21%, but also by 0.13% with random companies of the same industry. The difference could be luck.

## Limits

- Many companies do not name their customers. No link means "not stated", not "no customer".
- The first map and all portfolios cover only companies that are listed today, so those that failed or were bought are missing. That flatters every portfolio here, so the fair comparison is with all suppliers, not with the S&P 500. `everyone.py` removes this for the sales forecasts. For the portfolios it would take prices of dead companies (CRSP).
- Samsung, SK hynix and others that do not file with the SEC are seen only through others' reports.
