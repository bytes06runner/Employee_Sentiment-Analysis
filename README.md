# Employee Sentiment and Engagement Analysis

This project implements a complete sentiment analysis and predictive modeling workflow to evaluate employee engagement and sentiment using communication records (`test.csv`). 

## Project Structure
```
alpha1_internship/
├── test.csv                          # Input employee communications dataset
├── Employee_Sentiment_Analysis.ipynb # Main Jupyter Notebook containing code & observations
├── report.md                         # Detailed final analysis report
├── README.md                         # Setup, usage, and project overview
├── .env.example                      # Environment variables template
└── visualizations/                   # Folder containing generated plots
    ├── sentiment_distribution.png
    ├── monthly_sentiment_trends.png
    ├── email_activity_trends.png
    ├── message_length_by_sentiment.png
    └── actual_vs_predicted_regression.png
```

## Setup and Installation

### 1. Prerequisites
Ensure you have Python 3.8 or higher installed on your system.

### 2. Environment Setup
Clone or navigate to the project directory and install the required dependencies:
```bash
pip install pandas numpy matplotlib seaborn textblob scikit-learn
```

### 3. Placing the Dataset
Ensure `test.csv` is placed in the project root directory.

### 4. Running the Jupyter Notebook
You can open and run the notebook in JupyterLab or VS Code:
```bash
jupyter lab
# or
jupyter notebook
```
Open `Employee_Sentiment_Analysis.ipynb` and execute the cells sequentially.

---

## Methodology Summary

### Task 1: Sentiment Labeling
Sentiments are classified using the `TextBlob` library based on the message polarity score:
- **Positive**: Polarity $> 0.05$
- **Neutral**: $-0.05 \le \text{Polarity} \le 0.05$
- **Negative**: Polarity $< -0.05$

### Task 2: Exploratory Data Analysis (EDA)
Comprehensive exploration of sentiment counts, character lengths, monthly activity trends, and sentiment counts over time. Plots are automatically generated and saved in the `visualizations/` folder.

### Task 3: Monthly Scoring
Each message is mapped to a score:
- Positive message: `+1`
- Negative message: `-1`
- Neutral message: `0`

Scores are aggregated monthly for each employee and reset at the beginning of each month.

### Task 4: Employee Ranking
For each month, employees are sorted by score and alphabetically (A-Z) by email as a tie-breaker. The top 3 positive and top 3 negative employees are generated for each month.

### Task 5: Flight Risk Identification
Employees are flagged as a flight risk if they send **4 or more negative emails in any rolling 30-day window**, regardless of calendar month boundaries.

### Task 6: Predictive Modeling
A Linear Regression model is trained using scikit-learn to predict monthly sentiment scores.
- **Features (X)**: Monthly message frequency, average message character length, total word count.
- **Target (y)**: Cumulative monthly score.

---

## Key Findings

### 1. Flight Risk Employees
The rolling window analysis identified **8 employees** at risk of leaving due to sustained negative communication:
- `bobette.riner@ipgdirect.com`
- `eric.bass@enron.com`
- `john.arnold@enron.com`
- `johnny.palmer@enron.com`
- `lydia.delgado@enron.com`
- `patti.thompson@enron.com`
- `rhonda.denton@enron.com`
- `sally.beck@enron.com`

### 2. Predictive Model Results
- **Mean Squared Error (MSE)**: `4.4761`
- **R-squared ($R^2$)**: `0.4878` (our communication metrics explain approximately **48.8%** of the variance in monthly sentiment scores).
- **Key Coefficients**:
  - **Message Count**: `+0.2579` (more emails correlate with a higher, more positive score since the bulk of messages are positive/neutral).
  - **Average Message Length**: `-0.0003` (longer character count slightly correlates with lower scores).
  - **Total Word Count**: `+0.0031` (higher overall word output correlates with a more positive score).

*For a highly detailed breakdown of the methodology, rankings, and deep-dive analysis, please see [report.md](file:///Users/srijeetbanerjee/Desktop/alpha1_internship/report.md).*
