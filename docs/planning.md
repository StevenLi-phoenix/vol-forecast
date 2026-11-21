# Planning

## Deadlines

| Date | Item |
|---|---|
| Mon 11/23, 23:59 ET | Mid-project progress report → Gradescope (`report/progress_report.pdf`) |
| Mon 11/23, 19:15 | Check-in with Daniel |
| 12/13 | Final project |

## Questions for the instructor (post on Ed or email)

> **Final project questions (Weekly volatility forecasting — Steven Li & Xi Lu)**
> 1. Do tree-based methods (regression tree / random forest / gradient boosting) count as one of our three methods, or should we keep KNN as the third?
> 2. For the MLP, does changing the architecture (depth/width) count as a different feature representation, or do we need input transformations?
> 3. In walk-forward CV we leave a 1-week gap between training and validation folds. Our features look back up to 12 weeks and the target is next week's volatility — is a 1-week gap enough?

- [ ] Posted / sent
- [ ] Answers recorded below

## Next steps toward the final

- [ ] MLP family (third method if trees are not approved)
- [ ] Full grid: 3 methods × 4 feature representations × 6 regularisation values; val MSE vs regularisation plot per method
- [ ] Select final models on validation only; evaluate on 2019+ test set once
- [ ] Residual analysis vs VIX and through the 2020 crash
- [ ] Move EDA (`notebooks/EDA.ipynb`) and model results into `notebooks/final_project.ipynb` and `report/report.tex`
- [ ] Bias–variance discussion and limitations

## Answers from the instructor

_(fill in)_
