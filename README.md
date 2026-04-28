# NLP Applications Capstone

## Overview

This project performs sentiment analysis on Amazon product reviews using Python natural language processing libraries. The main script allows a user to load a review dataset, preprocess the review text, remove stop words, analyse the sentiment of individual reviews, and compare the similarity between two reviews.

The project is implemented as a menu-driven command-line application and is designed to demonstrate practical NLP preprocessing and review analysis workflows.

## Project Structure

- `sentiment_analysis.py` - the main Python script for loading, preprocessing, and analysing reviews
- `Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv` - the review dataset used by the script
- `requirements.txt` - the Python dependencies required for the project

## What the Project Does

The script allows the user to:

1. Load the Amazon review dataset
2. Extract and clean the `reviews.text` column
3. Tokenise the reviews and remove stop words
4. Perform sentiment analysis on a selected review using TextBlob
5. Compare the similarity of two reviews using spaCy

## Technologies Used

- Python
- pandas
- spaCy
- TextBlob

## Requirements

Install the dependencies listed in `requirements.txt`:

```bash
pip install -r "11. NLP Applications/requirements.txt"
```

You will also need the spaCy language model referenced in the project. If it is not already installed, run:

```bash
python -m spacy download en_core_web_md
```

## How to Run the Project

From the repository root, run:

```bash
python "11. NLP Applications/sentiment_analysis.py"
```

The application will display a menu with options to:

- load the dataset
- preprocess the review data
- remove stop words and tokenise the reviews
- analyse the sentiment of a selected review
- compare the similarity of two reviews

## Expected Output

Running the script will produce interactive console output showing:

- dataset loading confirmation
- summary information about the review column
- cleaned and tokenised review processing steps
- sentiment labels and polarity scores for selected reviews
- similarity scores and descriptive labels for compared reviews

## Notes

- The menu options should generally be run in order because later steps depend on data prepared in earlier steps.
- The script uses TextBlob for sentiment scoring and spaCy for review similarity and token preprocessing.
- The project focuses on demonstrating NLP workflow concepts rather than building a production-grade sentiment model.