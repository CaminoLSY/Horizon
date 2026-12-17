# Horizon: Quantitative Finance and Sequential Decision-Making

Studies of prediction and decision-making under uncertainty: cost-sensitive
model selection for fraud risk, and market-return forecasting under strict
temporal validation. Each study is a self-contained package with a synthetic
smoke configuration, tests, and archived results.

## Studies

| Study | Question | Result | Code |
|---|---|---|---|
| [Cost-sensitive bandit fraud](sequential_decisions/cost_sensitive_bandit_fraud/README.md) | Can a contextual bandit choose among fraud models as business scenarios shift? | Linear TS avg reward −0.820 vs Random −0.980 over 60 rolling windows on IEEE-CIS | [`sequential_decisions/cost_sensitive_bandit_fraud`](sequential_decisions/cost_sensitive_bandit_fraud/) |

## Citation

If you use a study, cite its paper (see the Study README) and this repository
([`CITATION.cff`](CITATION.cff)).

## License

MIT.
