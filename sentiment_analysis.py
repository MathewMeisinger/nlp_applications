'''
Capstone Project - NLP Applications

This capstone project performs sentiment analysis on a dataset of Amazon
product reviews. The dataset is a CSV file containing Amazon product reviews
from May 2019, created by Datafiniti and accessed through Kaggle.

The project also includes a short report covering:
    1. A description of the dataset used.
    2. Details of the preprocessing steps.
    3. Evaluation of the results.
    4. Insights into the strengths and limitations of the model.

Requirements:
The accompanying requirements.txt file lists the libraries used in this
project. Python 3.13 was used to support the selected spaCy library version.
'''
# Import required libraries
import pandas as pd
import spacy
from textblob import TextBlob

# Load the English language model used for similarity comparisons
nlp = spacy.load("en_core_web_md")


def similarity_compare(review1, review2, nlp):
    '''
    Compare two reviews using spaCy's similarity calculation.

    Args:
        review1: The first review to compare.
        review2: The second review to compare.
        nlp: The loaded spaCy language model.

    Returns:
        A tuple containing the similarity score and a text label describing
        the degree of similarity.
    '''
    doc1 = nlp(review1)
    doc2 = nlp(review2)

    similarity_score = doc1.similarity(doc2)

    if similarity_score >= 0.99:
        similarity_text = 'Exact Match!'
    elif similarity_score <= 0:
        similarity_text = 'Complete opposite'
    elif similarity_score < 0.5:
        similarity_text = 'Not very similar'
    elif similarity_score < 0.99:
        similarity_text = 'Quite Similar'
    else:
        similarity_text = 'Unclassified similarity'

    return similarity_score, similarity_text


def single_sentiment_analysis(review):
    '''
    Perform sentiment analysis on a single review.

    Args:
        review: The review text to analyse.

    Returns:
        A tuple containing the sentiment label and polarity score.
    '''
    # Analyse the review using TextBlob
    blob = TextBlob(review)
    # Extract the polarity score
    polarity = blob.sentiment.polarity

    # Classify the sentiment from the polarity score
    if polarity == 0:
        sentiment = 'Neutral'
    elif polarity > 0:
        sentiment = 'Positive' if polarity < 0.5 else 'Very Positive'
    else:
        sentiment = 'Negative' if polarity > -0.5 else 'Very Negative'

    return sentiment, polarity


def remove_stop_words(cleaned_df):
    '''
    Tokenise the cleaned reviews and remove stop words and punctuation.

    Args:
        cleaned_df: A cleaned pandas Series containing review text.

    Returns:
        A list of token lists with stop words and punctuation removed.
    '''
    # Tokenise the reviews efficiently using spaCy's pipeline
    docs = nlp.pipe(cleaned_df, n_process=-1, batch_size=2000)

    # Remove stop words and punctuation while lemmatising and lowercasing
    tokens_no_stop = [
        [
            token.lemma_.lower()
            for token in doc
            if not token.is_stop and not token.is_punct
        ]
        for doc in docs
    ]
    return tokens_no_stop


def preprocess_data(df):
    '''
    Preprocess the review data for sentiment analysis.

    The function extracts the `reviews.text` column, removes missing values,
    strips leading and trailing whitespace, and converts all text to lowercase.

    Args:
        df: The input pandas DataFrame containing the review dataset.

    Returns:
        A cleaned pandas Series of review text.
    '''
    # Extract the 'reviews.text' column
    reviews_data = df['reviews.text']
    print('\nDescribe Reviews Column\n', reviews_data.describe())

    # Drop all null values from the review data
    clean_reviews = reviews_data.dropna()
    print('Null values removed.')

    # Clean each review by removing leading and trailing whitespace and
    # converting to lowercase
    clean_reviews = clean_reviews.apply(lambda x: x.strip().lower())

    # Return the cleaned reviews
    return clean_reviews


def load_data(file):
    '''
    Load the dataset from a CSV file.

    Args:
        file: The file path to the dataset.

    Returns:
        A pandas DataFrame containing the loaded data, or an empty DataFrame
        if loading fails.
    '''
    # Handle any file-loading errors gracefully
    try:
        # Load the dataset, confirm success, and return the DataFrame
        df = pd.read_csv(file)
        print('Successfully loaded data.')
        return df
    except Exception as e:
        # Print an error message and return an empty DataFrame if loading fails
        print(f"Error loading data: {e}")
        return pd.DataFrame()


if __name__ == "__main__":
    '''
    Main execution block for the project.

    This menu-driven interface coordinates loading the dataset, preprocessing
    the review data, removing stop words, performing sentiment analysis, and
    comparing review similarity.
    '''
    # Menu system that allows the user to access different functions
    while True:
        print('\nWelcome to the Sentiment Analysis Menu.')
        print(
            '''
Select an option by entering the corresponding number below.
Input '0' to exit.\n
1. Load the dataset
2. Preprocess the data.
3. Remove stop words and tokenize the reviews.
4. Obtain the sentiment of a single review
5. Compare the sentiments of 2 reviews.
'''
            )

        choice = input('Your choice here: ')

        if choice == '0':
            print('Goodbye!')
            # Exit the loop
            break
        elif choice == '1':
            # Load the dataset
            df = load_data(
                (
                    'Datafiniti_Amazon_Consumer_Reviews_of_'
                    'Amazon_Products_May19.csv'
                )
            )
            if df.empty:
                print("No data to process.")
        elif choice == '2':
            # Preprocess the data
            # Check whether the dataset has been loaded successfully
            if 'df' not in locals() or df.empty:
                print('Please load the data first (Option 1).')
                continue
            # Ensure errors are caught
            try:
                # Call the preprocessing function and store the cleaned reviews
                clean_reviews = preprocess_data(df)
            except Exception as e:
                print(f"Error preprocessing data: {e}")
        elif choice == '3':
            # Tokenise the reviews and remove stop words
            # Check whether the reviews have already been preprocessed
            if 'clean_reviews' not in locals():
                print('Please preprocess the data first (Option 2).')
                continue
            # Ensure errors are caught
            try:
                # Call the stop-word removal function
                final_clean_reviews = remove_stop_words(clean_reviews)
            except Exception as e:
                print(f"Error removing stop words: {e}")

        elif choice == '4':
            # Perform sentiment analysis on the selected review
            try:
                # Take the review index and reconstruct the cleaned review text
                idx = int(input('Index of review: '))
                # Ensure the index is within the valid range
                if idx < 0 or idx >= len(final_clean_reviews):
                    print('Index out of range')
                    continue
                review_tokens = final_clean_reviews[idx]
                review = " ".join(review_tokens)

                # Call the sentiment analysis function using the cleaned review
                sentiment, polarity = single_sentiment_analysis(review)

                # Display the original review, sentiment, and polarity
                print('Review:\n', clean_reviews.iloc[idx])
                print('Sentiment: ', sentiment)
                print('Polarity: ', polarity)
            except Exception as e:
                print(f"\nError performing sentiment analysis: {e}")
                print('Try loading and preprocessing the data first.')
        elif choice == '5':
            # Compare the similarity of two selected reviews
            try:
                # Take the indices of the reviews to compare
                idx1 = int(input('First index to compare: '))
                idx2 = int(input('Second index to compare: '))
                # Ensure both indices are within the acceptable range
                if ((idx1 < 0 or idx2 < 0)
                    or idx1 >= len(clean_reviews)
                        or idx2 >= len(clean_reviews)):
                    print('One of the indices was out of range.')
                    print(f'Indices between 0 and {len(clean_reviews)}')
                    continue
                # Compare the original reviews for similarity, including
                # stop words and sentence structure
                review1 = clean_reviews.iloc[idx1]
                review2 = clean_reviews.iloc[idx2]

                # Call the similarity comparison function
                similarity_score, similarity_text = similarity_compare(
                    review1, review2, nlp
                                                                       )

                # Display the similarity results
                print('Review 1:\n', review1)
                print('Review 2:\n', review2)
                print(f'Similarity Score: {similarity_score:.4f}')
                print('Similarity Label: ', similarity_text)
            except Exception as e:
                print(f"\nError performing comparison: {e}")
                print('Try loading and preprocessing the data first.')
