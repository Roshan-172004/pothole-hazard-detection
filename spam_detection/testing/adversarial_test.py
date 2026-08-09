"""Adversarial testing for spam detection model robustness."""

import logging
from typing import List, Dict
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score

import config
from predict import SpamDetector

logger = logging.getLogger(__name__)


class AdversarialTester:
    """Test model robustness against adversarial examples."""

    def __init__(self, model_name='random_forest'):
        """
        Initialize adversarial tester.

        Args:
            model_name (str): Model to test
        """
        self.detector = SpamDetector(model_name=model_name)
        self.model_name = model_name
        self.results = {}

    def test_character_perturbation(self, email, iterations=5):
        """
        Test robustness to character perturbations.

        Args:
            email (str): Original email
            iterations (int): Number of perturbations

        Returns:
            dict: Test results
        """
        logger.info("Testing character perturbation...")
        predictions = []
        perturbations = []

        # Original prediction
        original_result = self.detector.predict(email)
        predictions.append(original_result['is_spam'])

        # Add perturbations
        for i in range(iterations):
            # Random character replacement
            perturbed = list(email)
            if len(perturbed) > 0:
                idx = np.random.randint(0, len(perturbed))
                perturbed[idx] = chr(np.random.randint(97, 123))  # Replace with random letter
                perturbed_email = ''.join(perturbed)
                result = self.detector.predict(perturbed_email)
                predictions.append(result['is_spam'])
                perturbations.append(perturbed_email)

        # Consistency check
        consistency = sum(1 for p in predictions if p == predictions[0]) / len(predictions)

        return {
            'test': 'character_perturbation',
            'original_label': original_result['label'],
            'consistency': consistency,
            'predictions': predictions,
            'iterations': iterations
        }

    def test_case_sensitivity(self, email):
        """
        Test robustness to case changes.

        Args:
            email (str): Original email

        Returns:
            dict: Test results
        """
        logger.info("Testing case sensitivity...")
        results_list = []

        # Original
        original = self.detector.predict(email)
        results_list.append(('original', original['is_spam']))

        # Uppercase
        upper = self.detector.predict(email.upper())
        results_list.append(('uppercase', upper['is_spam']))

        # Lowercase
        lower = self.detector.predict(email.lower())
        results_list.append(('lowercase', lower['is_spam']))

        # Check consistency
        consistent = all(r[1] == results_list[0][1] for r in results_list)

        return {
            'test': 'case_sensitivity',
            'results': results_list,
            'consistent': consistent,
            'original_label': original['label']
        }

    def test_whitespace_injection(self, email):
        """
        Test robustness to whitespace injection.

        Args:
            email (str): Original email

        Returns:
            dict: Test results
        """
        logger.info("Testing whitespace injection...")
        results_list = []

        # Original
        original = self.detector.predict(email)
        results_list.append(('original', original['is_spam']))

        # Add spaces
        with_spaces = ' '.join(list(email))
        spaced = self.detector.predict(with_spaces)
        results_list.append(('spaces_between_chars', spaced['is_spam']))

        # Add newlines
        with_newlines = '\n'.join(email.split())
        newlined = self.detector.predict(with_newlines)
        results_list.append(('newlines', newlined['is_spam']))

        consistent = all(r[1] == results_list[0][1] for r in results_list)

        return {
            'test': 'whitespace_injection',
            'results': results_list,
            'consistent': consistent,
            'original_label': original['label']
        }

    def test_typo_simulation(self, email, num_typos=3):
        """
        Test robustness to typos.

        Args:
            email (str): Original email
            num_typos (int): Number of typos to introduce

        Returns:
            dict: Test results
        """
        logger.info(f"Testing typo simulation ({num_typos} typos)...")
        results_list = []

        # Original
        original = self.detector.predict(email)
        results_list.append(('original', original['is_spam']))

        # Introduce typos
        email_list = list(email)
        for _ in range(min(num_typos, len(email_list))):
            idx = np.random.randint(0, len(email_list))
            if email_list[idx].isalpha():
                # Swap adjacent characters
                if idx < len(email_list) - 1:
                    email_list[idx], email_list[idx + 1] = email_list[idx + 1], email_list[idx]

        typo_email = ''.join(email_list)
        typo_result = self.detector.predict(typo_email)
        results_list.append(('with_typos', typo_result['is_spam']))

        consistent = results_list[0][1] == results_list[1][1]

        return {
            'test': 'typo_simulation',
            'results': results_list,
            'consistent': consistent,
            'original_label': original['label'],
            'modified_email': typo_email
        }

    def test_obfuscation(self, email):
        """
        Test robustness to obfuscation techniques.

        Args:
            email (str): Original email

        Returns:
            dict: Test results
        """
        logger.info("Testing obfuscation techniques...")
        results_list = []

        # Original
        original = self.detector.predict(email)
        results_list.append(('original', original['is_spam']))

        # Number replacement (common obfuscation)
        obfuscated = email.replace('o', '0').replace('l', '1').replace('e', '3')
        obf_result = self.detector.predict(obfuscated)
        results_list.append(('number_substitution', obf_result['is_spam']))

        consistent = results_list[0][1] == results_list[1][1]

        return {
            'test': 'obfuscation',
            'results': results_list,
            'consistent': consistent,
            'original_label': original['label'],
            'obfuscated_email': obfuscated
        }

    def run_all_tests(self, test_emails: List[Dict[str, str]]):
        """
        Run all adversarial tests.

        Args:
            test_emails (List[Dict]): List of {'email': text, 'expected': label}

        Returns:
            dict: Comprehensive test results
        """
        logger.info(f"Running adversarial tests on {len(test_emails)} emails...")
        
        all_results = {
            'model': self.model_name,
            'total_tests': len(test_emails),
            'test_results': []
        }

        for i, email_dict in enumerate(test_emails):
            email = email_dict.get('email', '')
            logger.info(f"Testing email {i+1}/{len(test_emails)}")

            email_results = {
                'email_id': i,
                'original_email': email[:100] + '...' if len(email) > 100 else email,
                'tests': [
                    self.test_character_perturbation(email),
                    self.test_case_sensitivity(email),
                    self.test_whitespace_injection(email),
                    self.test_typo_simulation(email),
                    self.test_obfuscation(email),
                ]
            }

            all_results['test_results'].append(email_results)

        return all_results

    def generate_adversarial_report(self, test_results):
        """
        Generate a report from adversarial test results.

        Args:
            test_results (dict): Results from run_all_tests

        Returns:
            str: Formatted report
        """
        report = f"\n{'='*80}\n"
        report += f"ADVERSARIAL ROBUSTNESS REPORT - {self.model_name.upper()}\n"
        report += f"{'='*80}\n\n"

        consistency_scores = []
        for email_result in test_results['test_results']:
            report += f"Email {email_result['email_id']}:\n"
            report += f"  {email_result['original_email']}\n\n"

            for test in email_result['tests']:
                consistency = test.get('consistency', None)
                is_consistent = test.get('consistent', None)

                if consistency is not None:
                    consistency_scores.append(consistency)
                    report += f"  {test['test']}: Consistency = {consistency:.2%}\n"
                elif is_consistent is not None:
                    consistency_scores.append(1.0 if is_consistent else 0.0)
                    report += f"  {test['test']}: {'✓ Consistent' if is_consistent else '✗ Inconsistent'}\n"

            report += "\n"

        # Summary
        avg_consistency = np.mean(consistency_scores) if consistency_scores else 0
        report += f"{'='*80}\n"
        report += f"SUMMARY\n"
        report += f"{'='*80}\n"
        report += f"Average Consistency Score: {avg_consistency:.2%}\n"
        report += f"Total Tests Run: {test_results['total_tests']}\n"
        report += f"Robustness Rating: {'✓ Robust' if avg_consistency > 0.8 else '⚠ Moderate' if avg_consistency > 0.6 else '✗ Weak'}\n"
        report += f"{'='*80}\n"

        return report
