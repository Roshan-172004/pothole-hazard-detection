"""Feature extraction module for spam detection."""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from typing import Tuple, Dict, List
import logging
from textblob import TextBlob
import config
from .text_cleaner import TextCleaner

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """Extracts features from email text for model training and prediction."""

    def __init__(self):
        """
        Initialize the feature extractor.
        """
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=config.MAX_FEATURES,
            ngram_range=config.NGRAM_RANGE,
            min_df=config.MIN_DF,
            max_df=config.MAX_DF,
            lowercase=True,
            stop_words='english'
        )
        self.text_cleaner = TextCleaner()
        self.fitted = False

    def fit(self, texts: List[str]):
        """
        Fit the TF-IDF vectorizer on training data.

        Args:
            texts (List[str]): List of email texts
        """
        logger.info("Fitting TF-IDF vectorizer...")
        self.tfidf_vectorizer.fit(texts)
        self.fitted = True
        logger.info(f"Vectorizer fitted with vocabulary size: {len(self.tfidf_vectorizer.vocabulary_)}")

    def extract_tfidf_features(self, texts: List[str]) -> np.ndarray:
        """
        Extract TF-IDF features from texts.

        Args:
            texts (List[str]): List of email texts

        Returns:
            np.ndarray: TF-IDF feature matrix
        """
        if not self.fitted:
            raise ValueError("Vectorizer must be fitted before transform")
        return self.tfidf_vectorizer.transform(texts).toarray()

    def extract_statistical_features(self, texts: List[str]) -> np.ndarray:
        """
        Extract statistical features from texts.

        Args:
            texts (List[str]): List of email texts

        Returns:
            np.ndarray: Statistical features matrix
        """
        features_list = []

        for text in texts:
            stats = self.text_cleaner.extract_statistics(text)
            features_list.append(list(stats.values()))

        return np.array(features_list)

    def extract_sentiment_features(self, texts: List[str]) -> np.ndarray:
        """
        Extract sentiment features from texts.

        Args:
            texts (List[str]): List of email texts

        Returns:
            np.ndarray: Sentiment features matrix (polarity, subjectivity)
        """
        features_list = []

        for text in texts:
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity
            features_list.append([polarity, subjectivity])

        return np.array(features_list)

    def extract_keyword_features(self, texts: List[str]) -> np.ndarray:
        """
        Extract spam keyword features from texts.

        Args:
            texts (List[str]): List of email texts

        Returns:
            np.ndarray: Keyword features matrix
        """
        features_list = []

        for text in texts:
            text_lower = text.lower()
            keyword_count = sum(1 for keyword in config.SPAM_KEYWORDS if keyword in text_lower)
            features_list.append([keyword_count])

        return np.array(features_list)

    def extract_all_features(self, texts: List[str]) -> np.ndarray:
        """
        Extract all features from texts.

        Args:
            texts (List[str]): List of email texts

        Returns:
            np.ndarray: Combined feature matrix
        """
        # Extract TF-IDF features
        tfidf_features = self.extract_tfidf_features(texts)
        logger.info(f"TF-IDF features shape: {tfidf_features.shape}")

        # Extract statistical features
        if config.EXTRACT_STATISTICAL_FEATURES:
            stat_features = self.extract_statistical_features(texts)
            logger.info(f"Statistical features shape: {stat_features.shape}")
            tfidf_features = np.hstack([tfidf_features, stat_features])

        # Extract sentiment features
        if config.EXTRACT_SENTIMENT_FEATURES:
            sentiment_features = self.extract_sentiment_features(texts)
            logger.info(f"Sentiment features shape: {sentiment_features.shape}")
            tfidf_features = np.hstack([tfidf_features, sentiment_features])

        # Extract keyword features
        keyword_features = self.extract_keyword_features(texts)
        logger.info(f"Keyword features shape: {keyword_features.shape}")
        tfidf_features = np.hstack([tfidf_features, keyword_features])

        logger.info(f"Final feature matrix shape: {tfidf_features.shape}")
        return tfidf_features
