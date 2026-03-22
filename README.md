
# Responsible AI Fairness Evaluation

## Overview
This project implements a Responsible AI pipeline to evaluate fairness and bias in machine learning decision systems using a representative dataset.

## Features
- Machine Learning Model (Random Forest)
- Fairness Evaluation (IBM AIF360)
- Bias Mitigation Techniques
- Multiple Fairness Metrics

## Fairness Metrics Used
- Statistical Parity Difference
- Equal Opportunity Difference
- Average Odds Difference
- Disparate Impact
- Theil Index

## Fairness Thresholds
- SPD, EOD, AOD: between -0.1 and 0.1
- Disparate Impact: between 0.8 and 1.25
- Theil Index: less than 0.3

## Workflow
1. Load and preprocess dataset
2. Train classification model
3. Evaluate fairness across protected attributes
4. Apply bias mitigation techniques
5. Re-evaluate fairness

## Disclaimer
This project uses a representative dataset due to privacy constraints. No real confidential data is included.
