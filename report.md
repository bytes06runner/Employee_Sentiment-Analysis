# Employee Sentiment and Engagement Analysis - Project Report

## 1. Executive Summary
This report details the sentiment, engagement, and attrition risks of employees based on their email communications from 2010 to 2011. Using NLP (TextBlob) and regression analysis, we processed 2,191 messages to identify sentiment trends, rank employee engagement, flag flight risks, and predict sentiment scores.
- **Flight Risks**: Identified 8 employees experiencing periods of high dissatisfaction.
- **Sentiment**: 52.2% of messages were Positive, 37.3% were Neutral, and 10.5% were Negative.
- **Predictive Model**: A Linear Regression model was built using message counts, character lengths, and word counts, explaining 48.8% of the variance in monthly sentiment scores ($R^2 = 0.4878$).

---

## 2. Methodology & Approach

### Sentiment Labeling
We used the `TextBlob` library to calculate the polarity of each message body. 
- A custom thresholding system classifies sentiments:
  - **Positive**: Polarity $> 0.05$
  - **Negative**: Polarity $< -0.05$
  - **Neutral**: $-0.05 \le \text{Polarity} \le 0.05$

### Monthly Scoring
Each message's sentiment is mapped to a numerical value:
- Positive $= +1$
- Neutral $= 0$
- Negative $= -1$

These values are summed for each employee every month, resetting at the beginning of each calendar month.

### Flight Risk Identification
A rolling 30-day window evaluates the frequency of negative messages for each employee. Unlike monthly scores, this rolling window is continuous and flags any employee who sends **4 or more negative emails in any 30-day span**.

### Predictive Regression
Features aggregated per employee-month (Message Count, Average Character Length, Total Word Count) are split into 80% training and 20% testing sets to train a scikit-learn `LinearRegression` model.

---

## 3. Exploratory Data Analysis (EDA)

### Sentiment Distribution
- **Positive**: 1,144 emails (52.2%)
- **Neutral**: 817 emails (37.3%)
- **Negative**: 230 emails (10.5%)

This distribution indicates a generally positive tone, with negative emails representing a small minority.

### Key Observations from Visualizations
1. **Communication Volume**: Activity was highly variable, showing a peak in mid-2010 and late 2011.
2. **Sentiment Over Time**: Positive sentiment remained consistently above negative sentiment.
3. **Message Length**: Neutral emails showed the shortest character lengths, while positive and negative emails tended to be longer and more expressive.

---

## 4. Employee Rankings (Top 3 Pos / Neg)

Below are the top 3 positive and top 3 negative employees by month (sorted by score and alphabetically by email as a tie-breaker).

| Month | Top Positive Employees | Top Negative Employees |
| :--- | :--- | :--- |
| **2010-01** | 1. kayne.coulter@enron.com (8)<br>2. don.baughman@enron.com (5)<br>3. eric.bass@enron.com (5) | 1. rhonda.denton@enron.com (0)<br>2. johnny.palmer@enron.com (1)<br>3. bobette.riner@ipgdirect.com (2) |
| **2010-02** | 1. bobette.riner@ipgdirect.com (8)<br>2. john.arnold@enron.com (8)<br>3. don.baughman@enron.com (6) | 1. lydia.delgado@enron.com (1)<br>2. patti.thompson@enron.com (1)<br>3. sally.beck@enron.com (1) |
| **2010-03** | 1. sally.beck@enron.com (7)<br>2. lydia.delgado@enron.com (6)<br>3. bobette.riner@ipgdirect.com (4) | 1. eric.bass@enron.com (0)<br>2. rhonda.denton@enron.com (0)<br>3. don.baughman@enron.com (2) |
| **2010-04** | 1. don.baughman@enron.com (8)<br>2. john.arnold@enron.com (5)<br>3. bobette.riner@ipgdirect.com (4) | 1. eric.bass@enron.com (1)<br>2. patti.thompson@enron.com (2)<br>3. rhonda.denton@enron.com (3) |
| **2010-05** | 1. don.baughman@enron.com (7)<br>2. eric.bass@enron.com (5)<br>3. patti.thompson@enron.com (5) | 1. bobette.riner@ipgdirect.com (1)<br>2. john.arnold@enron.com (1)<br>3. johnny.palmer@enron.com (1) |
| **2010-06** | 1. don.baughman@enron.com (11)<br>2. patti.thompson@enron.com (7)<br>3. sally.beck@enron.com (7) | 1. bobette.riner@ipgdirect.com (0)<br>2. eric.bass@enron.com (0)<br>3. kayne.coulter@enron.com (1) |
| **2010-07** | 1. lydia.delgado@enron.com (10)<br>2. bobette.riner@ipgdirect.com (8)<br>3. eric.bass@enron.com (6) | 1. johnny.palmer@enron.com (-1)<br>2. sally.beck@enron.com (-1)<br>3. rhonda.denton@enron.com (0) |
| **2010-08** | 1. sally.beck@enron.com (15)<br>2. john.arnold@enron.com (5)<br>3. kayne.coulter@enron.com (5) | 1. bobette.riner@ipgdirect.com (0)<br>2. eric.bass@enron.com (0)<br>3. patti.thompson@enron.com (1) |
| **2010-09** | 1. patti.thompson@enron.com (7)<br>2. bobette.riner@ipgdirect.com (5)<br>3. johnny.palmer@enron.com (5) | 1. kayne.coulter@enron.com (1)<br>2. don.baughman@enron.com (2)<br>3. eric.bass@enron.com (2) |
| **2010-10** | 1. johnny.palmer@enron.com (7)<br>2. lydia.delgado@enron.com (6)<br>3. eric.bass@enron.com (5) | 1. sally.beck@enron.com (0)<br>2. don.baughman@enron.com (1)<br>3. kayne.coulter@enron.com (1) |
| **2010-11** | 1. sally.beck@enron.com (5)<br>2. eric.bass@enron.com (4)<br>3. patti.thompson@enron.com (4) | 1. john.arnold@enron.com (1)<br>2. johnny.palmer@enron.com (1)<br>3. rhonda.denton@enron.com (1) |
| **2010-12** | 1. john.arnold@enron.com (8)<br>2. don.baughman@enron.com (6)<br>3. sally.beck@enron.com (6) | 1. johnny.palmer@enron.com (0)<br>2. kayne.coulter@enron.com (0)<br>3. rhonda.denton@enron.com (0) |
| **2011-01** | 1. bobette.riner@ipgdirect.com (11)<br>2. eric.bass@enron.com (6)<br>3. sally.beck@enron.com (6) | 1. kayne.coulter@enron.com (-1)<br>2. john.arnold@enron.com (0)<br>3. patti.thompson@enron.com (2) |
| **2011-02** | 1. john.arnold@enron.com (14)<br>2. lydia.delgado@enron.com (7)<br>3. johnny.palmer@enron.com (6) | 1. rhonda.denton@enron.com (0)<br>2. bobette.riner@ipgdirect.com (1)<br>3. eric.bass@enron.com (1) |
| **2011-03** | 1. bobette.riner@ipgdirect.com (7)<br>2. lydia.delgado@enron.com (7)<br>3. john.arnold@enron.com (6) | 1. sally.beck@enron.com (-2)<br>2. johnny.palmer@enron.com (0)<br>3. don.baughman@enron.com (2) |
| **2011-04** | 1. bobette.riner@ipgdirect.com (9)<br>2. johnny.palmer@enron.com (9)<br>3. lydia.delgado@enron.com (9) | 1. john.arnold@enron.com (1)<br>2. kayne.coulter@enron.com (1)<br>3. patti.thompson@enron.com (1) |
| **2011-05** | 1. lydia.delgado@enron.com (8)<br>2. rhonda.denton@enron.com (8)<br>3. john.arnold@enron.com (7) | 1. patti.thompson@enron.com (-1)<br>2. bobette.riner@ipgdirect.com (1)<br>3. kayne.coulter@enron.com (1) |
| **2011-06** | 1. johnny.palmer@enron.com (14)<br>2. eric.bass@enron.com (10)<br>3. bobette.riner@ipgdirect.com (5) | 1. don.baughman@enron.com (0)<br>2. kayne.coulter@enron.com (0)<br>3. rhonda.denton@enron.com (1) |
| **2011-07** | 1. patti.thompson@enron.com (12)<br>2. sally.beck@enron.com (11)<br>3. john.arnold@enron.com (6) | 1. kayne.coulter@enron.com (0)<br>2. lydia.delgado@enron.com (1)<br>3. don.baughman@enron.com (2) |
| **2011-08** | 1. lydia.delgado@enron.com (8)<br>2. don.baughman@enron.com (6)<br>3. john.arnold@enron.com (6) | 1. bobette.riner@ipgdirect.com (1)<br>2. kayne.coulter@enron.com (1)<br>3. rhonda.denton@enron.com (1) |
| **2011-09** | 1. kayne.coulter@enron.com (9)<br>2. eric.bass@enron.com (7)<br>3. rhonda.denton@enron.com (7) | 1. john.arnold@enron.com (1)<br>2. sally.beck@enron.com (1)<br>3. johnny.palmer@enron.com (2) |
| **2011-10** | 1. lydia.delgado@enron.com (10)<br>2. kayne.coulter@enron.com (8)<br>3. john.arnold@enron.com (7) | 1. bobette.riner@ipgdirect.com (0)<br>2. johnny.palmer@enron.com (0)<br>3. rhonda.denton@enron.com (0) |
| **2011-11** | 1. patti.thompson@enron.com (9)<br>2. kayne.coulter@enron.com (8)<br>3. bobette.riner@ipgdirect.com (7) | 1. don.baughman@enron.com (1)<br>2. eric.bass@enron.com (1)<br>3. rhonda.denton@enron.com (1) |
| **2011-12** | 1. lydia.delgado@enron.com (6)<br>2. patti.thompson@enron.com (6)<br>3. kayne.coulter@enron.com (5) | 1. bobette.riner@ipgdirect.com (1)<br>2. johnny.palmer@enron.com (2)<br>3. eric.bass@enron.com (3) |

---

## 5. Flight Risk Analysis

### Criteria
A Flight Risk is defined as any employee who has sent **4 or more negative emails within any 30-day window** (evaluated on a rolling daily basis).

### Flagged Employees & Insights
The rolling count identified **8 unique employees** meeting the flight risk criteria:
1. `bobette.riner@ipgdirect.com`
2. `eric.bass@enron.com`
3. `john.arnold@enron.com`
4. `johnny.palmer@enron.com`
5. `lydia.delgado@enron.com`
6. `patti.thompson@enron.com`
7. `rhonda.denton@enron.com`
8. `sally.beck@enron.com`

**Observation**: These employees correspond to the most active email senders in the organization. The higher volume of sent messages naturally increases the probability of hitting the 4-message negative limit within 30 days, even if their overall sentiment score remains net-positive. A volume-normalized risk threshold could help refine this in future iterations.

---

## 6. Predictive Modeling

### Model Details
A Linear Regression model was trained on the aggregated employee monthly metrics.
- **Model Equation**:
  $$\text{Monthly Sentiment Score} = 0.279 + 0.258 \times (\text{Message Count}) - 0.0003 \times (\text{Avg Length}) + 0.0031 \times (\text{Total Word Count})$$

### Model Evaluation
- **Mean Squared Error (MSE)**: `4.4761`
- **R-squared ($R^2$)**: `0.4878`

### Feature Coefficients & Interpretation
1. **Message Count** ($\beta = 0.2579$): The strongest predictor. Each additional message sent increases the monthly sentiment score by $\approx 0.26$. Since most messages are positive, higher output is associated with positive alignment.
2. **Total Word Count** ($\beta = 0.0031$): A positive factor. Active, wordy emails tend to lean slightly positive in tone.
3. **Average Message Length** ($\beta = -0.0003$): A very weak negative factor. Longer character lengths are slightly associated with lower sentiment scores, which can happen when venting or writing long complaints.

---

## 7. Recommendations & Next Steps

1. **Volume Normalization for Flight Risk**: Modify the flight risk threshold from an absolute count (4 negative emails in 30 days) to a proportion (e.g., negative messages exceeding 20% of total messages sent in a 30-day window). This avoids misclassifying highly active, generally positive employees.
2. **Early Intervention**: HR and management should proactively schedule check-ins with the 8 flagged flight risk employees during periods of dense negative communication.
3. **Topic Modeling**: Apply Latent Dirichlet Allocation (LDA) to negative messages to automatically categorize the core complaints (e.g., workload, compensation, management conflict).
