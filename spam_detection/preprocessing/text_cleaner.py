"""Text preprocessing and cleaning module for spam detection."""

import re
import string
import logging
from typing import List, Tuple
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
import nltk

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

logger = logging.getLogger(__name__)


class TextCleaner:
    """Handles text preprocessing and cleaning operations."""

    def __init__(self, remove_stopwords=True, use_lemmatization=True):
        """
        Initialize the text cleaner.

        Args:
            remove_stopwords (bool): Whether to remove stopwords
            use_lemmatization (bool): Whether to use lemmatization or stemming
        """
        self.remove_stopwords = remove_stopwords
        self.use_lemmatization = use_lemmatization
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text: str) -> str:
        """
        Clean and preprocess text.

        Args:
            text (str): Raw email text

        Returns:
            str: Cleaned text
        """
        if not isinstance(text, str):
            return ""

        # Convert to lowercase
        text = text.lower()

        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)

        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)

        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)

        # Remove extra whitespace
        text = ' '.join(text.split())

        return text

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.

        Args:
            text (str): Cleaned text

        Returns:
            List[str]: List of tokens
        """
        tokens = word_tokenize(text)
        return tokens

    def remove_stopwords_from_tokens(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list.

        Args:
            tokens (List[str]): List of tokens

        Returns:
            List[str]: Filtered tokens
        """
        if not self.remove_stopwords:
            return tokens
        return [token for token in tokens if token not in self.stop_words]

    def normalize_tokens(self, tokens: List[str]) -> List[str]:
        """
        Normalize tokens using stemming or lemmatization.

        Args:
            tokens (List[str]): List of tokens

        Returns:
            List[str]: Normalized tokens
        """
        if self.use_lemmatization:
            return [self.lemmatizer.lemmatize(token) for token in tokens]
        else:
            return [self.stemmer.stem(token) for token in tokens]

    def process(self, text: str) -> str:
        """
        Complete text processing pipeline.

        Args:
            text (str): Raw email text

        Returns:
            str: Processed text
        """
        # Clean text
        cleaned = self.clean_text(text)

        # Tokenize
        tokens = self.tokenize(cleaned)

        # Remove stopwords
        tokens = self.remove_stopwords_from_tokens(tokens)

        # Normalize
        tokens = self.normalize_tokens(tokens)

        # Remove empty tokens
        tokens = [t for t in tokens if t.strip()]

        return ' '.join(tokens)

    def extract_statistics(self, text: str) -> dict:
        """
        Extract statistical features from text.

        Args:
            text (str): Raw email text

        Returns:
            dict: Statistical features
        """
        features = {}

        # Length features
        features['text_length'] = len(text)
        features['word_count'] = len(text.split())
        features['char_count'] = len([c for c in text if c.isalnum()])

        # Special character features
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['dollar_count'] = text.count('$')
        features['special_char_count'] = len([c for c in text if c in string.punctuation])

        # Case features
        features['uppercase_count'] = sum(1 for c in text if c.isupper())
        features['uppercase_ratio'] = features['uppercase_count'] / max(len(text), 1)

        # URL and email features
        features['url_count'] = len(re.findall(r'http\S+|www\S+', text))
        features['email_count'] = len(re.findall(r'\S+@\S+', text))

        # Average word length
        words = text.split()
        features['avg_word_length'] = sum(len(w) for w in words) / max(len(words), 1)

        return features
