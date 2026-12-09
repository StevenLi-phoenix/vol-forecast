# Slides outline (6-8 minutes, both presenters)

1. Problem and data: predict next week's log RV; Ken French + FRED; 1,893 weeks (RV time series figure from C).
2. Features and validation: 14 features, walk-forward CV, test from 2019 (leakage rules in one line).
3. Models and feature spaces: Ridge / KNN / MLP / CNN x Z0-Z3; why the first 8-week MLP overfit and how the inputs were shrunk.
4. Results: "validation MSE vs regularisation" figures (E), including the MLP/CNN λ curves.
5. Best models vs baselines: comparison bar chart (F).
6. Residuals: 2020 residual time series, where models fail (F).
7. Takeaways: bias-variance story, limitations.

Split: finance background (partner) / ML results (Steven). Export to `slides/slides.pdf` for Gradescope.
