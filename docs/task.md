# Tweet Sentiment Extraction

## Objective

Build a machine learning model that identifies the specific words or phrases in a tweet that express its sentiment (positive, negative, or neutral).

The model should:

- Analyze the tweet and its sentiment label.
- Identify the words or phrases responsible for that sentiment.
- Extract the most relevant text supporting the sentiment classification.

### Example

| Field           | Value                                 |
| --------------- | ------------------------------------- |
| Tweet           | `I absolutely love this new phone!`   |
| Sentiment       | Positive                              |
| Selected phrase | `absolutely love`                     |

## Dataset

The dataset contains three main columns:

| Column          | Description                                                                          |
| --------------- | ------------------------------------------------------------------------------------ |
| `text`          | The original tweet.                                                                  |
| `sentiment`     | The sentiment label (`positive`, `negative`, or `neutral`).                          |
| `selected_text` | The specific word or phrase that represents the sentiment (training data only).      |

### Dataset Size

| Split | Shape (rows, columns) |
| ----- | --------------------- |
| Train | `(27481, 4)`          |
| Test  | `(3534, 3)`           |

The test set has one column fewer than the train set because it has no `selected_text` target.

## What Needs to Be Predicted

Build an ML/NLP model that extracts the exact word or phrase from a tweet that best represents its sentiment.

### Example

| Column                   | Value                            |
| ------------------------ | -------------------------------- |
| `text`                   | `I hate waiting in long queues!` |
| `sentiment`              | Negative                         |
| `selected_text` (target) | `hate waiting`                   |

## Expected Output Format

```csv
id,selected_text
1,"hate waiting"
2,"absolutely love"
3,"not good"
```

> **Important:** Predict the exact text span, preserving spaces, punctuation, and special characters. This is a text span extraction problem, not just sentiment classification.
