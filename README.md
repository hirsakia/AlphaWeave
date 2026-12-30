# AlphaWeave

Who supplies whom is buried in annual reports. AlphaWeave reads it out with a local language model, teaches a small model to do the same with about 900 times less GPU time, and then tests openly what the map is worth.

**[Explore the map](https://hirsakia.github.io/alphaweave/)**: pick a company and read the sentence behind every link.

![A network of supply links that falls into groups: cloud and internet, drugs and health, retail, aircraft and defense, chips, cars, oil and gas, phones and media](map.jpg)

*Every dot is a company, every line a supply link read from the newest annual reports. The colors are groups found from the lines alone. They turn out to be industries.*

## Versions

| | What changed | Result |
|---|---|---|
| V2 | A graph neural network learns which stocks move together, from prices and company descriptions | AUC 0.84 to 0.97 on links hidden from it |
| V3 | Backtests, month by month | Sharpe ratio between -0.8 and 1.9, depending on where it starts |
| V4 | Rewritten for a fair test | Sharpe ratio 0.83, but 0.10 without the market's part |
| V5, V6 | Price patterns were not enough. The links should come from company reports | Groundwork |
| V7 | A local 8B language model reads 5,740 annual reports and checks every link | 75% of its links are right (keyword search 30%) |
| **V8** | It teaches a model 50 times smaller, which reads 27,472 reports of 4,250 companies | **73% right (keyword search 15%), with 900 times less GPU time** |

V2 to V6 are described in [`earlier_versions/`](earlier_versions/), with the code of V2.9.1 and V4. This page is about V7 and V8.

## Results

**Reading.** 300 links graded blind by a stronger model, 60 for each way, on the same 4,869 reports (2018 to 2026):

| | Links right | Finds of the customers that companies tag by name | GPU seconds for a report |
|---|---|---|---|
| Keyword search | 30% (20 to 43) | 80% | none |
| Word counts, logistic regression | 72% (59 to 81) | 81% | none |
| **Small model, 150 million weights** | **75% (63 to 84)** | 79% | **0.03** |
| Qwen3-8B with a second check | 75% (63 to 84) | 79% | 25 |
| Qwen3-8B, first reading only | 87% (76 to 93) | 61% | 9 |

**Reading everybody.** The small model then read 27,472 reports of 4,250 US companies in 11 GPU minutes, also those of 1,509 companies that have stopped reporting. Of 100 random links from companies that the LLM had never read, **73 are right (64 to 81)**. A keyword search gets 15 of 100 (9 to 23).

**Predicting.** Among 1,202 suppliers that were not in the first map, those whose customers did best then grew **4.6 points faster** than those whose customers did worst, beyond their own trend (95% range 2.8 to 6.6; 14,852 walk-forward forecasts). Random companies of the customers' industries give 2.9 points less (1.0 to 4.9). It holds for 530 suppliers that have stopped reporting (4.2 points, 0.9 to 7.8).

**What does not work.**

- **Earning money.** Two trading rules earned -0.6% (-7.2 to 4.4) and +2.3% (-2.5 to 7.1) a year after costs and six known factors, in 105 months. On the day a supplier reports, its stock does not move with its customers' news (0.00%, -0.85 to 0.87).
- **Warning of danger.** Suppliers whose customers do badly do not collapse more often than their own numbers suggest (+0.7 points, -0.6 to 2.3). When a customer's stock crashes, suppliers fall no more than past prices already tell.
- **Better forecasts on average.** The average miss of the sales forecast hardly improves (12.68 to 12.66 points). A graph neural network ties with a straight line.
- **Finding every customer.** Of the customers that companies tag by name, the small model finds 67% and a keyword search 71%, though that search lists 2.5 times as many links. Links from a keyword search also give nearly the same signal, so the models are worth accuracy, not signal.

## How it works

1. **Read** (`links.py`, `reader.py`): Qwen3-8B goes through every sentence about supply. It may only name companies that stand in the sentence.
2. **Check** (`verify.py`, `evidence.py`): for each link it looks up evidence in both companies' reports (BM25, bge embeddings, a cross-encoder) and thinks again when it is not sure.
3. **Learn** (`student.py`): ModernBERT-base learns from the checked answers. Five parts by company, three seeds; every report is read only by networks that never saw its company.
4. **Read everybody** (`everyone.py`): every US company with sales of $20 million or more since 2017, also those that are gone.
5. **Test**: next quarter's sales (`sales.py`, `gnn.py`), stocks (`alpha.py`, `hidden.py`), danger (`risk.py`), portfolio sizes by expected tail loss (`pipeline.py`).

Main tests were written into the code before any result was seen. Ranges come from drawing whole quarters and whole suppliers anew.

## Run it

    cd alphaweave
    pip install -r requirements.txt
    export SEC_CONTACT=you@example.com        # the SEC asks every program for a contact address
    python alphaweave.py find NVDA            # one company: suppliers, hidden suppliers, and a page with the proof
    python -m pytest -q                       # the tests run on invented data, without a GPU

`python draw_map.py`, one folder up, draws the picture at the top from the links. It needs `networkx`, `scipy` and `pillow` as well.

The large runs need a GPU with 24 GB. [`NOTES.md`](NOTES.md) has every step, every number and every limit.

## Limits

- About one link in four is wrong, mostly loans, one-off deals and links that point the wrong way. Every link keeps its sentence and the address of the report.
- No link means "not stated", not "no customer".
