# Step 4 protocol: the big search

**Committed before any strategy of this step was run.**

## Request

Sacha (2027-01-02): search as many complex strategies as possible,
combining techniques from Ernie Chan's book, the IE course, new ones and
more machine learning; grid search; then a loop: train, test, keep it if
the test is good, drop it otherwise, start again. No look-ahead, no
leakage, and overfitting and underfitting checks. Come back with the list
of strategies that pass.

## Why the test must not be 2022-2026 again

A loop that tests and drops until something passes will pass luck sooner
or later. 2022-2026 in the US has already been looked at in steps 1 to 3.
So the loop uses data that never served to choose anything, its pass mark
takes the number of attempts into account, and a last test stays locked
until the loop is over.

## Data

Every strategy is written in terms of roles (broad stocks, technology,
long bonds, gold...), so the same rules run on any market.

| Use | Market and years | Looked at before? |
|---|---|---|
| **Training** | US ETFs, 2008-2021 | Yes, all earlier steps |
| **Loop test** | US, **1973-2006**: index funds, Treasury returns computed from daily yields, gold, S&P GSCI | Only trend signals on S&P 500 and Nasdaq, 2001-2007 |
| **Last test, opened once** | Europe and Japan 2014-2026, China 2018-2026 | Only Atlas itself, with and without filter |
| | US 2022-2026 | Yes: counted, but flagged as used |

1973-2006 has what the training years lack: high inflation, bonds that
fall for years (1977-1981), a slow crash (2000-2002) and a fast one
(1987). Roles appear when their data do (most stock funds in the 1980s;
emerging markets in 1994; no high yield or inflation-linked bonds).

Machine-learning models are refitted every year on the past only. During
training they never see data before 2006, which belong to the loop test.
In the loop test they learn from 1970 on, in the last test from US data
up to the decision date.

## Accounting

Weekly decision on the last close of the week, 10 bp on turnover, cash
earns the T-bill rate. Mass search on weekly returns, everything tested is
recomputed on daily returns. Two classes, always reported apart:

- **Plain**: no short position, no borrowing. Atlas could run it as is.
- **Extended**: borrowing and short positions, up to twice the capital;
  borrowing costs the T-bill rate + 1%, shorts 0.5% a year.

## Training score (and the underfitting check)

Sharpe over cash in four blocks (2008-2010, 2011-2014, 2015-2018,
2019-2021), on actual data and on data without the bond tailwind of those
years (as in step 3). Score = average of the blocks minus half their
standard deviation, the lower of the two data sets. A strategy whose
training Sharpe is not above both the S&P 500's and the fixed mix's is
**underfitted**: dropped before the test.

Averages of many good settings are preferred to the single best one.

## Loop test: what "a good test" means

A strategy passes if, over 1973-2006 (or from its first possible year):

1. its Sharpe beats the S&P 500's by 0.20 or more, and beats the fixed mix
   (stocks, bonds, commodities, cash);
2. its worst drop is at most half the S&P 500's, and never beyond -25%;
3. it beats the S&P 500's Sharpe in both halves (1973-1989, 1990-2006);
4. it still does with costs three times higher and one day of delay;
5. **luck check**: a one-sided block bootstrap of the Sharpe gain,
   corrected for every strategy ever sent to this test
   (Benjamini-Hochberg, 10%).

Each round sends at most 20 strategies. Later rounds may learn from
earlier results; that is why rule 5 counts all of them.

## Overfitting checks, for each strategy that passes

- drop in Sharpe from training to test;
- probability of backtest overfitting (CSCV) of its family;
- small changes to its settings must not break it;
- comparison with random strategies drawn from the same building blocks.

## Last test

At most 10 survivors, opened once, all reported. "Convincing" means:

- a better Sharpe than the local index in at least 3 of the 4 markets,
  and than the local fixed mix in at least 3 of 4;
- a worst drop never beyond -25%.

The share of random strategies from the same building blocks that would
also pass is reported next to it: it says how hard the test was. If
nothing passes, the report says so.

Nothing is installed in the live version in this step.

## Amendments (before any strategy was sent to the loop test)

- 2027-01-02, after the first 150,000 random strategies: the training
  winners were those that always hold technology, which beat the S&P 500
  by 6 points a year in 2008-2021. That is hindsight. The second training
  data set now also gives every stock group the same average return as the
  S&P 500, on top of removing the bond tailwind.
- 2027-01-02, after four rounds (70 strategies sent, 37 pass), last test
  still closed. Random strategies averaged by hundreds pass the loop test
  too, so passing it says the building blocks work, not that our choice of
  settings does. Two additions:
  1. every survivor is also compared with a "crowd" of random strategies;
  2. as is usual once a method is validated, the same methods may be
     refitted on both periods together (1973-2006 and 2008-2021, eight
     blocks). Those versions have only the last test as proof, and say so.
     At most 3 of the 10 places in the last test go to them.
